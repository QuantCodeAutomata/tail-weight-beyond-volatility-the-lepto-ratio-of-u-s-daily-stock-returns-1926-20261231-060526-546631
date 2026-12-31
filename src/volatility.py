"""Ex-ante conditional volatility filters (Section 7, Eqs. 7-10).

GARCH, GJR-GARCH and EWMA recursions come from the ``arch`` package, whose default
backcast is the exponentially weighted average of early squared residuals of Section 7.
In every filter the variance of day t uses information up to day t-1 only.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from arch.univariate import GARCH, ConstantMean, EWMAVariance, Normal, StudentsT, ZeroMean
from arch.univariate.base import ARCHModelFixedResult
from scipy.optimize import minimize

from src import config


@dataclass(frozen=True)
class FilterResult:
    """A fitted filter: parameters, log-likelihood, ex-ante volatility and z-scores."""

    params: dict[str, float]
    loglikelihood: float
    volatility: pd.Series
    standardized: pd.Series


def persistence(params: dict[str, float]) -> float:
    """alpha + gamma/2 + beta (gamma is zero for the symmetric model)."""
    return params["alpha[1]"] + 0.5 * params.get("gamma[1]", 0.0) + params["beta[1]"]


def half_life(params: dict[str, float]) -> float:
    """Half-life of volatility shocks in trading days (Section 7)."""
    return float(np.log(0.5) / np.log(persistence(params)))


def fit_garch(
    returns: pd.Series,
    asymmetric: bool = False,
    student_t: bool = False,
) -> FilterResult:
    """Maximum-likelihood fit of a constant-mean GARCH(1,1) or GJR-GARCH(1,1).

    Parameters
    ----------
    returns: daily returns in percent.
    asymmetric: add the GJR leverage term gamma * 1[eps < 0].
    student_t: unit-variance Student-t innovations instead of Gaussian ones.
    """
    model = ConstantMean(returns, rescale=False)
    model.volatility = GARCH(p=1, o=int(asymmetric), q=1)
    model.distribution = StudentsT() if student_t else Normal()
    result = model.fit(disp="off", tol=1e-9, options={"maxiter": 2000})
    if result.convergence_flag != 0:
        raise RuntimeError(f"GARCH optimizer did not converge: {result.optimization_result.message}")
    return _filter_result(result)


def _filter_result(result: ARCHModelFixedResult) -> FilterResult:
    """Collect parameters, likelihood, ex-ante volatility and z-scores of an arch result."""
    return FilterResult(
        params={name: float(value) for name, value in result.params.items()},
        loglikelihood=float(result.loglikelihood),
        volatility=result.conditional_volatility.rename("volatility"),
        standardized=result.std_resid.rename("z"),
    )


def _gjr_t_model(returns: pd.Series) -> ConstantMean:
    model = ConstantMean(returns, rescale=False)
    model.volatility = GARCH(p=1, o=1, q=1)
    model.distribution = StudentsT()
    return model


def _gjr_t_vector(mu: float, omega: float, alpha: float, gamma: float, nu: float, target: float) -> np.ndarray:
    """arch parameter order with beta = persistence - alpha - gamma/2."""
    return np.array([mu, omega, alpha, gamma, target - alpha - 0.5 * gamma, nu])


def constrained_gjr_t(returns: pd.Series, fitted: FilterResult, target: float) -> FilterResult:
    """GJR-GARCH-t with persistence set to ``target`` at the fitted long-run variance (Table 4).

    mu, alpha, gamma and nu keep their fitted values, beta absorbs the change of
    persistence and omega = V (1 - target) preserves the fitted long-run variance V.
    """
    if not 0.0 < target < 1.0:
        raise ValueError("persistence must lie strictly between 0 and 1")
    p = fitted.params
    long_run_variance = p["omega"] / (1.0 - persistence(p))
    vector = _gjr_t_vector(
        p["mu"], long_run_variance * (1.0 - target), p["alpha[1]"], p["gamma[1]"], p["nu"], target
    )
    return _filter_result(_gjr_t_model(returns).fix(vector))


def refit_constrained_gjr_t(returns: pd.Series, fitted: FilterResult, target: float) -> FilterResult:
    """Constrained maximum likelihood over (mu, omega, alpha, gamma, nu) at persistence ``target``."""
    model = _gjr_t_model(returns)
    start = np.array([fitted.params[name] for name in ("mu", "omega", "alpha[1]", "gamma[1]", "nu")])
    start[1] = returns.var(ddof=0) * (1.0 - target)
    optimum = minimize(
        lambda free: -model.fix(_gjr_t_vector(*free, target)).loglikelihood / len(returns),
        start,
        method="SLSQP",
        bounds=[(None, None), (1e-8, None), (0.0, 1.0), (0.0, 1.0), (2.05, 100.0)],
        constraints={"type": "ineq", "fun": lambda free: target - free[2] - 0.5 * free[3]},
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not optimum.success:
        raise RuntimeError(f"Constrained GJR-GARCH-t fit did not converge: {optimum.message}")
    return _filter_result(model.fix(_gjr_t_vector(*optimum.x, target)))


def ewma_filter(returns: pd.Series, lam: float = config.EWMA_LAMBDA, mean: float = 0.0) -> FilterResult:
    """RiskMetrics EWMA: var_t = lam var_{t-1} + (1-lam) eps_{t-1}^2 with eps = r - mean.

    Nothing is estimated; ``mean`` defaults to the RiskMetrics zero-mean convention.
    """
    model = ZeroMean(returns - mean, rescale=False)
    model.volatility = EWMAVariance(lam)
    model.distribution = Normal()
    result = model.fix([])
    return replace(_filter_result(result), params={"lambda": lam, "mean": mean})


def rolling_filter(returns: pd.Series, window: int = config.ROLLING_WINDOW, mean: float = 0.0) -> FilterResult:
    """Standardize by the standard deviation of the previous ``window`` returns.

    The first ``window`` days have no estimate and are dropped. The 1/(n-1) or 1/n
    choice rescales every day alike and cannot change a lepto ratio.
    """
    if window < 2:
        raise ValueError("window must be at least 2")
    volatility = returns.rolling(window).std(ddof=0).shift(1).dropna().rename("volatility")
    standardized = ((returns.loc[volatility.index] - mean) / volatility).rename("z")
    return FilterResult(
        params={"window": float(window), "mean": mean},
        loglikelihood=float("nan"),
        volatility=volatility,
        standardized=standardized,
    )
