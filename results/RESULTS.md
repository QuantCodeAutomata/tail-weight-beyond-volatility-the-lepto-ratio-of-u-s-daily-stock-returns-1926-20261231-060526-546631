# Results

Replication of V. Polimenis (IoBA Karachi), *Tail Weight Beyond Volatility: The Lepto Ratio of
U.S. Daily Stock Returns, 1926-2026*, arXiv:2612.48842v1, November 2026
(<https://arxiv.org/abs/2612.48842>).

A value is **reproduced** if it agrees with the paper to the printed rounding or within 10% with
the same sign, **not reproduced** if it has the opposite sign, differs by more than 50%, or a
structural statement does not hold, and **partially reproduced** otherwise. Counts fixed by the
data (years, days) must match exactly, and bounds stated by the paper must be respected.
All experiments use the paper's full configuration.

## Summary

| experiment | compared | reproduced | partially reproduced | not reproduced |
|---|---|---|---|---|
| exp1 | 36 | 36 | 0 | 0 |
| exp2 | 15 | 15 | 0 | 0 |
| exp3 | 77 | 76 | 1 | 0 |
| exp4 | 42 | 42 | 0 | 0 |
| exp5 | 20 | 20 | 0 | 0 |
| exp6 | 28 | 24 | 3 | 1 |
| exp7 | 20 | 20 | 0 | 0 |
| all | 238 | 233 | 4 | 1 |

## Annual 1-bit lepto-regression of U.S. daily market excess returns, fiscal years 1926–2025

Command: `python -m exp.exp1`. Setup (Sections 3 and 5): for each July–June fiscal year, sort the daily returns, take the split
that maximizes p(1−p)d², and report lR² = 1 − max B(k)/σ² with the 1/n total variance. The same
regression is applied to all days pooled. Reproduces Table 1 and the pooled ratio.
Outputs: `exp1_table1.csv`, `exp1_sample.csv`, `exp1_moment_convention.csv`,
`exp1_annual_lepto_ratio.png`.

The sample runs from 1926-07-01 to 2026-06-30: 26,274 days in 100
fiscal years of 228 to 302 days. In 100 of 100 years the split agrees with a depth-one
regression tree fitted to the returns themselves. The pooled ratio is 0.578.

Comparison with the paper:

| quantity | paper | replicated | verdict |
|---|---|---|---|
| Table 1 Lepto ratio: mean | 0.451 | 0.450546 | reproduced |
| Table 1 Lepto ratio: median | 0.443 | 0.442672 | reproduced |
| Table 1 Lepto ratio: min | 0.324 | 0.324567 | reproduced |
| Table 1 Lepto ratio: min_year | 1976 | 1976 | reproduced |
| Table 1 Lepto ratio: max | 0.637 | 0.63722 | reproduced |
| Table 1 Lepto ratio: max_year | 1939 | 1939 | reproduced |
| Table 1 Total energy (%^2): mean | 1.130 | 1.13011 | reproduced |
| Table 1 Total energy (%^2): median | 0.605 | 0.605151 | reproduced |
| Table 1 Total energy (%^2): min | 0.172 | 0.172049 | reproduced |
| Table 1 Total energy (%^2): min_year | 1964 | 1964 | reproduced |
| Table 1 Total energy (%^2): max | 7.876 | 7.8758 | reproduced |
| Table 1 Total energy (%^2): max_year | 2008 | 2008 | reproduced |
| Table 1 Excess kurtosis: mean | 3.66 | 3.66024 | reproduced |
| Table 1 Excess kurtosis: median | 2.03 | 2.03168 | reproduced |
| Table 1 Excess kurtosis: min | -0.50 | -0.495647 | reproduced |
| Table 1 Excess kurtosis: min_year | 1976 | 1976 | reproduced |
| Table 1 Excess kurtosis: max | 35.6 | 35.6389 | reproduced |
| Table 1 Excess kurtosis: max_year | 1987 | 1987 | reproduced |
| Table 1 Mean absolute deviation (% per day): mean | 0.685 | 0.684936 | reproduced |
| Table 1 Mean absolute deviation (% per day): median | 0.574 | 0.573985 | reproduced |
| Table 1 Mean absolute deviation (% per day): min | 0.295 | 0.294626 | reproduced |
| Table 1 Mean absolute deviation (% per day): min_year | 1964 | 1964 | reproduced |
| Table 1 Mean absolute deviation (% per day): max | 2.055 | 2.05534 | reproduced |
| Table 1 Mean absolute deviation (% per day): max_year | 1932 | 1932 | reproduced |
| Table 1 Optimal left child p\*: mean | 0.407 | 0.406893 | reproduced |
| Table 1 Optimal left child p\*: median | 0.417 | 0.416667 | reproduced |
| Table 1 Optimal left child p\*: min | 0.028 | 0.0275591 | reproduced |
| Table 1 Optimal left child p\*: min_year | 1987 | 1987 | reproduced |
| Table 1 Optimal left child p\*: max | 0.730 | 0.730159 | reproduced |
| Table 1 Optimal left child p\*: max_year | 1984 | 1984 | reproduced |
| Pooled lepto ratio | 0.578 | 0.578192 | reproduced |
| Trading days | 26274 | 26274 | reproduced |
| Fiscal years | 100 | 100 | reproduced |
| Minimum days per year | 228 | 228 | reproduced |
| Median days per year | 253 | 253 | reproduced |
| Maximum days per year | 302 | 302 | reproduced |

## Gaussian benchmark, finite-sample bias, and the Geary bound: Monte Carlo verification of Lemmas 1 and 2

Command: `python -m exp.exp2`. Setup (Sections 3–4, Appendix A): three samples of 10 million N(0,1) draws for Lemma 1; 10,000
samples per length for the finite-sample bias; one sample of 2 million draws for each population
value; both Geary bounds checked in every simulated sample. No market data.
Outputs: `exp2_lemma1.csv`, `exp2_appendix_a.csv`, `exp2_finite_sample_bias.csv` and `.png`,
`exp2_population.csv`, `exp2_geary_bound.csv`, `exp2_mean_split.csv`.

The sample lepto ratio is biased downwards and converges to 1 − 2/π as the length grows. The
largest excess of lR² over the first Geary bound in any simulated sample is 5.2e-15, which is
floating-point error.

Comparison with the paper:

| quantity | paper | replicated | verdict |
|---|---|---|---|
| Gaussian population lepto ratio | 0.3634 | 0.363374 | reproduced |
| Gaussian optimal left share p\* | 0.5 | 0.500105 | reproduced |
| Gaussian right child mean | 0.7979 | 0.798116 | reproduced |
| Gaussian left child mean | -0.7979 | -0.79778 | reproduced |
| Gaussian Geary ratio G | 0.798 | 0.797888 | reproduced |
| Gaussian 1 - G^2 (bound attained) | 0.3634 | 0.363374 | reproduced |
| Appendix A argmax of B(z) | 0.000 | 0 | reproduced |
| Mean lepto ratio, n = 250 | 0.3596 | 0.359698 | reproduced |
| Sd of lepto ratio, n = 250 | 0.021 | 0.0211273 | reproduced |
| Mean lepto ratio, n = 100 | 0.353 | 0.353309 | reproduced |
| Population lepto ratio, uniform | 0.25 | 0.25003 | reproduced |
| Population lepto ratio, student_t | 0.437 | 0.437333 | reproduced |
| Population lepto ratio, laplace | 0.500 | 0.500108 | reproduced |
| Largest violation of lR^2 <= first Geary bound | 1e-12 | 5.21805e-15 | reproduced |
| Largest violation of first <= second Geary bound | 1e-12 | 0 | reproduced |

## What explains the annual lepto ratio: tail weight, the Geary bound, scale invariance, and split geometry

Command: `python -m exp.exp3`. Setup (Sections 4.3 and 6): cross-section of the 100 fiscal years; OLS with HC1 standard errors
(HC3 also for the unit-slope test), the Geary-bound regression, split geometry, the effect of
removing 19 October 1987 and the Student-t kurtosis mapping. Reproduces Table 2, equation (6),
Figures 1 and 2.
Outputs: `exp3_table2.csv`, `exp3_kurtosis_specification.csv`, `exp3_scale_invariance.csv`,
`exp3_geary_regression.csv`, `exp3_split_geometry.csv`, `exp3_probe_sensitivity.csv`,
`exp3_crash_sensitivity.csv`, `exp3_student_t_mapping.csv`, `exp3_figure1_tail_and_scale.png`,
`exp3_figure2_bound_and_geometry.png`.

The annual lepto ratio is explained by tail weight and hardly at all by volatility, skewness or
calendar time, as in the paper. No year lies above 1 − G² (years above the bound:
0). The Spearman ρ for 1 − G², blank in Table 2, is
0.961.

The one partial result is the standardized break point near p\* = 0.1. The paper does not specify
which years enter the value −0.9; the median over years within 0.03 of p\* = 0.1 is used here,
and the result depends on that width:

| half_width | probe_years | median_standardized_break |
|---|---|---|
| 0.01 | 1 | -0.895054 |
| 0.02 | 2 | -0.804471 |
| 0.03 | 4 | -0.735021 |
| 0.05 | 4 | -0.735021 |

Comparison with the paper:

| quantity | paper | replicated | verdict |
|---|---|---|---|
| Table 2 1 - G^2: pearson_r | 0.96 | 0.963015 | reproduced |
| Table 2 1 - G^2: r2 | 0.93 | 0.927399 | reproduced |
| Table 2 ln K: pearson_r | 0.90 | 0.901957 | reproduced |
| Table 2 ln K: spearman_rho | 0.89 | 0.885653 | reproduced |
| Table 2 ln K: r2 | 0.81 | 0.813526 | reproduced |
| Table 2 excess kurtosis: pearson_r | 0.79 | 0.792849 | reproduced |
| Table 2 excess kurtosis: spearman_rho | 0.89 | 0.885653 | reproduced |
| Table 2 excess kurtosis: r2 | 0.63 | 0.62861 | reproduced |
| Table 2 split balance 4p\*(1-p\*): pearson_r | -0.61 | -0.604826 | reproduced |
| Table 2 split balance 4p\*(1-p\*): spearman_rho | -0.47 | -0.470028 | reproduced |
| Table 2 split balance 4p\*(1-p\*): r2 | 0.37 | 0.365814 | reproduced |
| Table 2 absolute skewness: pearson_r | 0.52 | 0.521115 | reproduced |
| Table 2 absolute skewness: spearman_rho | 0.46 | 0.457282 | reproduced |
| Table 2 absolute skewness: r2 | 0.27 | 0.271561 | reproduced |
| Table 2 left share p\*: pearson_r | -0.50 | -0.501672 | reproduced |
| Table 2 left share p\*: spearman_rho | -0.40 | -0.400193 | reproduced |
| Table 2 left share p\*: r2 | 0.25 | 0.251675 | reproduced |
| Table 2 break point: pearson_r | -0.50 | -0.495331 | reproduced |
| Table 2 break point: spearman_rho | -0.34 | -0.33954 | reproduced |
| Table 2 break point: r2 | 0.25 | 0.245353 | reproduced |
| Table 2 skewness: pearson_r | -0.38 | -0.3752 | reproduced |
| Table 2 skewness: spearman_rho | -0.36 | -0.355104 | reproduced |
| Table 2 skewness: r2 | 0.14 | 0.140775 | reproduced |
| Table 2 ln sigma^2: pearson_r | 0.21 | 0.206951 | reproduced |
| Table 2 ln sigma^2: spearman_rho | 0.13 | 0.135302 | reproduced |
| Table 2 ln sigma^2: r2 | 0.04 | 0.0428289 | reproduced |
| Table 2 calendar year: pearson_r | -0.17 | -0.172289 | reproduced |
| Table 2 calendar year: spearman_rho | -0.18 | -0.18363 | reproduced |
| Table 2 calendar year: r2 | 0.03 | 0.0296834 | reproduced |
| kurtosis_specification: intercept | 0.281 | 0.280578 | reproduced |
| kurtosis_specification: slope | 0.0986 | 0.0986273 | reproduced |
| kurtosis_specification: r2 | 0.81 | 0.813526 | reproduced |
| kurtosis_specification: doubling_effect | 0.07 | 0.0683632 | reproduced |
| kurtosis_specification: augmented_r2 | 0.83 | 0.826866 | reproduced |
| kurtosis_specification: max_abs_t_added | 1.6 | 1.54645 | reproduced |
| scale_invariance: correlation | 0.990 | 0.989909 | reproduced |
| scale_invariance: origin_slope | 0.472 | 0.471497 | reproduced |
| scale_invariance: origin_r2 | 0.987 | 0.987296 | reproduced |
| scale_invariance: log_slope | 1.029 | 1.02922 | reproduced |
| scale_invariance: log_slope_se_hc1 | 0.0145 | 0.0144649 | reproduced |
| scale_invariance: unit_t_hc1 | 2.00 | 2.01975 | reproduced |
| scale_invariance: unit_p_hc1 | 0.048 | 0.0461392 | reproduced |
| scale_invariance: unit_p_hc3 | 0.054 | 0.0518655 | reproduced |
| geary_regression: correlation | 0.963 | 0.963015 | reproduced |
| geary_regression: slope | 0.813 | 0.813605 | reproduced |
| geary_regression: slope_se_hc1 | 0.040 | 0.0396938 | reproduced |
| geary_regression: r2 | 0.93 | 0.927399 | reproduced |
| geary_regression: joint_t_bound | 9.6 | 9.68125 | reproduced |
| geary_regression: joint_t_ln_k | 2.5 | 2.53105 | reproduced |
| geary_regression: max_overshoot | 0.0004 | 0 | reproduced |
| geary_regression: gap_balance_correlation | -0.87 | -0.865959 | reproduced |
| split_geometry: break_mean_correlation | 0.24 | 0.241763 | reproduced |
| split_geometry: years_break_below_mean | 72 | 72 | reproduced |
| split_geometry: binomial_z | 4.4 | 4.4 | reproduced |
| split_geometry: binomial_p | 0.0001 | 1.25792e-05 | reproduced |
| split_geometry: median_standardized_break | -0.13 | -0.130342 | reproduced |
| split_geometry: spearman_break_p_star | 0.998 | 0.998002 | reproduced |
| split_geometry: probe_median_standardized_break | -0.9 | -0.735021 | partially reproduced |
| split_geometry: probe_normal_quantile | -1.28 | -1.28155 | reproduced |
| split_geometry: lowest_p_star | 0.028 | 0.0275591 | reproduced |
| split_geometry: lowest_p_star_standardized_break | -1.86 | -1.85659 | reproduced |
| crash_sensitivity: lr2_fall | 0.05 | 0.0469214 | reproduced |
| crash_sensitivity: geary_bound_fall | 0.15 | 0.153243 | reproduced |
| crash_sensitivity: excess_kurtosis_fall | 0.73 | 0.731781 | reproduced |
| student_t_mapping: correlation | 0.885 | 0.884598 | reproduced |
| student_t_mapping: mae | 0.031 | 0.030779 | reproduced |
| fiscal 1929: gap below bound | 0.10 | 0.100924 | reproduced |
| fiscal 1929: p\* | 0.127 | 0.126712 | reproduced |
| fiscal 1987: gap below bound | 0.09 | 0.0933845 | reproduced |
| fiscal 1987: p\* | 0.028 | 0.0275591 | reproduced |
| fiscal 2019: gap below bound | 0.09 | 0.085546 | reproduced |
| fiscal 2019: p\* | 0.126 | 0.126482 | reproduced |
| fiscal 1948: gap below bound | 0.06 | 0.0586536 | reproduced |
| fiscal 1948: p\* | 0.187 | 0.187279 | reproduced |
| fiscal 2017: gap below bound | 0.06 | 0.0574681 | reproduced |
| fiscal 2017: p\* | 0.104 | 0.103586 | reproduced |
| named years among the four lowest ratios | 4 | 4 | reproduced |

## Ex-ante GARCH(1,1)-normal and GJR-GARCH-t standardization: how much of the within-year lepto excess does volatility clustering remove?

Command: `python -m exp.exp4`. Setup (Section 7, Eqs. 7–11): maximum likelihood on all 26,274 days, ex-ante standardization
(the volatility of day t uses information up to day t−1), annual lepto ratios, 10,000 Gaussian
samples per year length, one-sided rejection counts, pooled z and paired tests. Reproduces the
raw, GARCH-normal and GJR-t rows of Table 3.
Outputs: `exp4_estimates.csv`, `exp4_crash_day.csv`, `exp4_table3.csv`.

Parameter estimates, the treatment of 19 October 1987 and the shares of the excess removed match
the paper. Volatility standardization leaves most of the within-year excess in place.

| series | mean_lr2 | excess | share_removed | reject_5pct | reject_1pct | pooled_z | paired_t | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|
| raw | 0.450546 | 0.0909131 | 0 | 88 | 79 | 44.1041 |  |  |
| GARCH-normal | 0.427724 | 0.068091 | 0.251031 | 79 | 61 | 33.0326 | 5.67724 | 2.98048e-08 |
| GJR-t | 0.42245 | 0.0628169 | 0.309045 | 75 | 55 | 30.474 | 6.15493 | 6.34767e-09 |

Comparison with the paper:

| quantity | paper | replicated | verdict |
|---|---|---|---|
| GARCH-normal: mu | 0.0562 | 0.056189 | reproduced |
| GARCH-normal: omega | 0.0137 | 0.0136955 | reproduced |
| GARCH-normal: alpha[1] | 0.105 | 0.105002 | reproduced |
| GARCH-normal: beta[1] | 0.884 | 0.883828 | reproduced |
| GARCH-normal: persistence | 0.989 | 0.98883 | reproduced |
| GARCH-normal: half_life | 62 | 61.7084 | reproduced |
| GARCH-normal: long_run_variance | 1.22 | 1.22613 | reproduced |
| GARCH-normal: long_run_volatility | 1.11 | 1.10731 | reproduced |
| GJR-t: omega | 0.0108 | 0.010774 | reproduced |
| GJR-t: alpha[1] | 0.037 | 0.0369378 | reproduced |
| GJR-t: gamma[1] | 0.117 | 0.117307 | reproduced |
| GJR-t: beta[1] | 0.894 | 0.89353 | reproduced |
| GJR-t: nu | 5.94 | 5.94026 | reproduced |
| GJR-t: half_life | 64 | 63.3671 | reproduced |
| 19 Oct 1987: return | -17.4 | -17.44 | reproduced |
| 19 Oct 1987 GARCH-normal: forecast volatility | 2.1 | 2.09342 | reproduced |
| 19 Oct 1987 GARCH-normal: z | -8.4 | -8.35771 | reproduced |
| 19 Oct 1987 GJR-t: forecast volatility | 2.5 | 2.49469 | reproduced |
| 19 Oct 1987 GJR-t: z | -7.0 | -7.01571 | reproduced |
| GARCH-normal: share of years where the ratio falls | 0.73 | 0.73 | reproduced |
| GJR-t: share of years where the ratio falls | 0.74 | 0.74 | reproduced |
| Table 3 raw: mean_lr2 | 0.4505 | 0.450546 | reproduced |
| Table 3 raw: excess | 0.0910 | 0.0909131 | reproduced |
| Table 3 raw: reject_5pct | 88 | 88 | reproduced |
| Table 3 raw: reject_1pct | 79 | 79 | reproduced |
| Table 3 raw: pooled_z | 44.1 | 44.1041 | reproduced |
| Table 3 GARCH-normal: mean_lr2 | 0.4277 | 0.427724 | reproduced |
| Table 3 GARCH-normal: excess | 0.0681 | 0.068091 | reproduced |
| Table 3 GARCH-normal: share_removed | 0.25 | 0.251031 | reproduced |
| Table 3 GARCH-normal: reject_5pct | 79 | 79 | reproduced |
| Table 3 GARCH-normal: reject_1pct | 61 | 61 | reproduced |
| Table 3 GARCH-normal: pooled_z | 33.1 | 33.0326 | reproduced |
| Table 3 GARCH-normal: paired_t | 5.7 | 5.67724 | reproduced |
| Table 3 GARCH-normal: wilcoxon_p | 0.0001 | 2.98048e-08 | reproduced |
| Table 3 GJR-t: mean_lr2 | 0.4224 | 0.42245 | reproduced |
| Table 3 GJR-t: excess | 0.0629 | 0.0628169 | reproduced |
| Table 3 GJR-t: share_removed | 0.31 | 0.309045 | reproduced |
| Table 3 GJR-t: reject_5pct | 73 | 75 | reproduced |
| Table 3 GJR-t: reject_1pct | 56 | 55 | reproduced |
| Table 3 GJR-t: pooled_z | 30.1 | 30.474 | reproduced |
| Table 3 GJR-t: paired_t | 6.2 | 6.15493 | reproduced |
| Table 3 GJR-t: wilcoxon_p | 0.0001 | 6.34767e-09 | reproduced |

## Alternative volatility filters: RiskMetrics EWMA (λ = 0.94) and rolling 21-day standardization

Command: `python -m exp.exp5`. Setup (Section 7): EWMA with λ = 0.94 and the standard deviation of the previous 21 returns;
nothing is estimated. Both are run with a zero mean; the first 21 days are dropped by the rolling
filter. Reproduces the EWMA and rolling rows of Table 3.
Outputs: `exp5_table3.csv`, `exp5_noise_check.csv`, `exp5_mean_convention.csv`.

The ranking of the four filters by share removed (GJR-t, GARCH-normal, EWMA, rolling) is the
paper's. On Gaussian returns of constant volatility the excess over the null is
-0.0041 without a filter, 0.0052 with EWMA and 0.0124 with the rolling filter,
which confirms that estimation noise in the volatility adds tail weight.

Other mean conventions:

| series | mean_lr2 | share_removed | reject_5pct | reject_1pct | paired_t | wilcoxon_p |
|---|---|---|---|---|---|---|
| EWMA, zero mean | 0.434513 | 0.176363 | 82 | 68 | 4.25446 | 2.1073e-05 |
| EWMA, full-sample mean | 0.43353 | 0.187175 | 81 | 68 | 4.39901 | 1.22243e-05 |
| Rolling 21-day, zero mean | 0.440123 | 0.114652 | 85 | 71 | 2.09382 | 0.151635 |
| Rolling 21-day, full-sample mean | 0.439665 | 0.119688 | 85 | 72 | 2.17352 | 0.120155 |
| Rolling 21-day, window mean | 0.436301 | 0.156692 | 83 | 74 | 2.84824 | 0.00576291 |

Comparison with the paper:

| quantity | paper | replicated | verdict |
|---|---|---|---|
| Table 3 EWMA: mean_lr2 | 0.4345 | 0.434513 | reproduced |
| Table 3 EWMA: excess | 0.0749 | 0.0748794 | reproduced |
| Table 3 EWMA: share_removed | 0.18 | 0.176363 | reproduced |
| Table 3 EWMA: reject_5pct | 81 | 82 | reproduced |
| Table 3 EWMA: reject_1pct | 69 | 68 | reproduced |
| Table 3 EWMA: pooled_z | 36.3 | 36.3258 | reproduced |
| Table 3 EWMA: paired_t | 4.3 | 4.25446 | reproduced |
| Table 3 EWMA: wilcoxon_p | 0.0001 | 2.1073e-05 | reproduced |
| Table 3 Rolling 21-day: mean_lr2 | 0.4401 | 0.440123 | reproduced |
| Table 3 Rolling 21-day: excess | 0.0806 | 0.0804897 | reproduced |
| Table 3 Rolling 21-day: share_removed | 0.11 | 0.114652 | reproduced |
| Table 3 Rolling 21-day: reject_5pct | 85 | 85 | reproduced |
| Table 3 Rolling 21-day: reject_1pct | 72 | 71 | reproduced |
| Table 3 Rolling 21-day: pooled_z | 38.9 | 39.0339 | reproduced |
| Table 3 Rolling 21-day: paired_t | 2.1 | 2.09382 | reproduced |
| Table 3 Rolling 21-day: wilcoxon_p | 0.15 | 0.151635 | reproduced |
| share removed, rank of GJR-t | 1 | 1 | reproduced |
| share removed, rank of GARCH-normal | 2 | 2 | reproduced |
| share removed, rank of EWMA | 3 | 3 | reproduced |
| share removed, rank of Rolling 21-day | 4 | 4 | reproduced |

## Does tail shape vary over time? Testing GJR-GARCH-t standardized residuals against the model's own Student-t(5.94) null, and constrained half-life refits

Command: `python -m exp.exp6`. Setup (Sections 7–8): GJR-GARCH-t residuals against 10,000 unit-variance t(5.94) samples per year
length; two-sided 5% tests; refits with persistence α + γ/2 + β set to 0.98, 0.95 and 0.90.
Reproduces the t-null results, Table 4 and Figure 3.
Outputs: `exp6_null_test.csv`, `exp6_table4.csv`, `exp6_decades.csv`,
`exp6_seed_sensitivity.csv`, `exp6_figure3_annual_ratios.png`.

The unconstrained results match: 22 rejections, 10 too fat and 12 too thin, and the decade
regimes. The paper does not specify how persistence is constrained. Two constructions are
reported: "long-run variance held" keeps μ, α, γ, ν and the fitted long-run variance and lets β
and ω move; "re-estimated" maximizes the likelihood over all parameters under the constraint. The
first is compared with Table 4 because it reproduces the likelihood losses; the second loses far
less likelihood than the paper reports.

| persistence | method | half_life | loglikelihood_change | too_fat | too_thin |
|---|---|---|---|---|---|
| fitted | fitted | 63.3671 | 0 | 10 | 12 |
| 0.98 | long-run variance held | 34.3096 | -56.1058 | 7 | 13 |
| 0.98 | re-estimated | 34.3096 | -9.48778 | 10 | 12 |
| 0.95 | long-run variance held | 13.5134 | -447.862 | 7 | 14 |
| 0.95 | re-estimated | 13.5134 | -124.424 | 5 | 12 |
| 0.9 | long-run variance held | 6.57881 | -1018.27 | 5 | 12 |
| 0.9 | re-estimated | 6.57881 | -383.256 | 5 | 11 |

With the first construction the too-fat count at persistence 0.98 and 0.90 and the too-thin count
at 0.95 differ from Table 4 by more than 10%, and the too-thin count at 0.98 differs by one year.
Re-simulating the t null with other seeds, and with 200,000 samples per length, shows how much the
counts move with simulation noise:

| seed | null_samples | persistence | too_fat | too_thin |
|---|---|---|---|---|
| 1 | 10000 | fitted | 10 | 13 |
| 1 | 10000 | 0.98 | 7 | 12 |
| 1 | 10000 | 0.95 | 7 | 13 |
| 1 | 10000 | 0.9 | 6 | 12 |
| 2 | 10000 | fitted | 9 | 13 |
| 2 | 10000 | 0.98 | 7 | 13 |
| 2 | 10000 | 0.95 | 7 | 13 |
| 2 | 10000 | 0.9 | 6 | 12 |
| 3 | 10000 | fitted | 9 | 13 |
| 3 | 10000 | 0.98 | 7 | 12 |
| 3 | 10000 | 0.95 | 7 | 13 |
| 3 | 10000 | 0.9 | 6 | 12 |
| 4 | 10000 | fitted | 10 | 12 |
| 4 | 10000 | 0.98 | 7 | 13 |
| 4 | 10000 | 0.95 | 7 | 13 |
| 4 | 10000 | 0.9 | 6 | 12 |
| 20260630 | 200000 | fitted | 9 | 13 |
| 20260630 | 200000 | 0.98 | 7 | 12 |
| 20260630 | 200000 | 0.95 | 7 | 14 |
| 20260630 | 200000 | 0.9 | 6 | 12 |

The too-thin count is not identical across half-lives in this replication, unlike Table 4. The
paper's conclusion still holds with the first construction: faster volatility dynamics lower the
number of too-fat years only partly, do not reduce the number of too-thin years below 12, and cost
much likelihood.

Comparison with the paper:

| quantity | paper | replicated | verdict |
|---|---|---|---|
| t null: rejections | 22 | 22 | reproduced |
| t null: too_fat | 10 | 10 | reproduced |
| t null: too_thin | 12 | 12 | reproduced |
| t null: binomial_p | 4e-9 | 3.88451e-09 | reproduced |
| t null: mean_lr2 | 0.4224 | 0.42245 | reproduced |
| t null: null_mean | 0.4296 | 0.429674 | reproduced |
| t null: pooled_z | -2.1 | -2.06724 | reproduced |
| t(5.94) population lepto ratio | 0.438 | 0.438761 | reproduced |
| 1940s mean ratio | 0.495 | 0.495406 | reproduced |
| 1970s mean ratio | 0.383 | 0.382674 | reproduced |
| Table 4 persistence fitted: half_life | 64 | 63.3671 | reproduced |
| Table 4 persistence fitted: loglikelihood_change | 0 | 0 | reproduced |
| Table 4 persistence fitted: too_fat | 10 | 10 | reproduced |
| Table 4 persistence fitted: too_thin | 12 | 12 | reproduced |
| Table 4 persistence 0.98: half_life | 34 | 34.3096 | reproduced |
| Table 4 persistence 0.98: loglikelihood_change | -56 | -56.1058 | reproduced |
| Table 4 persistence 0.98: too_fat | 9 | 7 | partially reproduced |
| Table 4 persistence 0.98: too_thin | 12 | 13 | reproduced |
| Table 4 persistence 0.95: half_life | 13.5 | 13.5134 | reproduced |
| Table 4 persistence 0.95: loglikelihood_change | -447 | -447.862 | reproduced |
| Table 4 persistence 0.95: too_fat | 7 | 7 | reproduced |
| Table 4 persistence 0.95: too_thin | 12 | 14 | partially reproduced |
| Table 4 persistence 0.9: half_life | 6.6 | 6.57881 | reproduced |
| Table 4 persistence 0.9: loglikelihood_change | -1017 | -1018.27 | reproduced |
| Table 4 persistence 0.9: too_fat | 6 | 5 | partially reproduced |
| Table 4 persistence 0.9: too_thin | 12 | 12 | reproduced |
| Table 4: too-fat count never rises as the half-life shortens (1 = holds) | 1 | 1 | reproduced |
| Table 4: too-thin count is the same at every half-life (1 = holds) | 1 | 0 | not reproduced |

## Pooled versus annual lepto ratios and the law of total cumulance decomposition of pooled excess kurtosis

Command: `python -m exp.exp7`. Setup (Section 8): one lepto-regression on all days for raw and standardized returns against
10,000 Gaussian samples of length 26,274; day-weighted law of total cumulance; pooled Geary bound.
Outputs: `exp7_pooled.csv`, `exp7_cumulance.csv`, `exp7_geary_bound.csv`, `exp7_within_year.csv`.

Most of the pooled excess is a mixture of variances across years. The reported cross-year share of
0.78 is one minus the ratio of the average annual excess kurtosis to the pooled one; the
direct and amplification terms together are 0.72 of the pooled excess kurtosis. The simulated
null at the pooled length has mean 0.3633 and standard deviation 0.0021.

Comparison with the paper:

| quantity | paper | replicated | verdict |
|---|---|---|---|
| pooled raw: lr2 | 0.578 | 0.578192 | reproduced |
| pooled raw: z | 104 | 102.506 | reproduced |
| pooled GARCH-normal: lr2 | 0.444 | 0.443453 | reproduced |
| pooled GARCH-normal: share_removed | 0.61 | 0.627241 | reproduced |
| pooled GJR-t: lr2 | 0.441 | 0.441425 | reproduced |
| pooled GJR-t: z | 38 | 37.2546 | reproduced |
| cumulance: pooled_kappa4 | 21.75 | 21.7468 | reproduced |
| cumulance: within_kappa4 | 15.38 | 15.3847 | reproduced |
| cumulance: between_kappa4 | 6.17 | 6.17044 | reproduced |
| cumulance: mean_terms_share | 0.01 | 0.00881516 | reproduced |
| cumulance: c2 | 1.5 | 1.54223 | reproduced |
| cumulance: kappa_tilde | 4.5 | 4.53762 | reproduced |
| cumulance: pooled_excess_kurtosis | 16.1 | 16.1218 | reproduced |
| cumulance: direct_term | 4.6 | 4.62669 | reproduced |
| cumulance: amplification_term | 6.9 | 6.99805 | reproduced |
| cumulance: annual_mean_excess_kurtosis | 3.6 | 3.56849 | reproduced |
| cumulance: cross_year_share | 0.78 | 0.778655 | reproduced |
| geary_bound: pooled_lr2 | 0.578 | 0.578192 | reproduced |
| geary_bound: within_year_bound | 0.587 | 0.587409 | reproduced |
| geary_bound: annual_average_bound | 0.466 | 0.464473 | reproduced |

## Deviations from the paper

- **Data source.** The paper's source, the Fama/French 3 Factors [Daily] file, is used directly.
  The series is the CRSP value-weighted excess return since 1926, which exchange price feeds do not
  cover. The library revises its history with each database update, so a later download can give
  slightly different values. Sample dates and length equal the paper's.
- **Moment estimators.** The paper does not specify them. Annual skewness and excess kurtosis use
  the small-sample corrected estimators, which match Table 1: mean annual excess kurtosis
  3.66 and maximum 35.6, against 3.57 and 34.9 with 1/n moment ratios.
  The cumulance decomposition of Section 8 uses 1/n moments, as its identity requires.
- **Simulations.** Seeds, the number of repetitions of the large samples and the number of samples
  at the pooled length are not specified by the paper; they are set in `src/config.py`.
- **Scale invariance.** The R² of the regression through the origin is the uncentred one
  (0.987), which matches the paper; the centred value is 0.980.
- **Largest overshoot of the Geary bound.** The paper reports 0.0004. With MAD and σ both computed
  around the year mean with 1/n, Lemma 2 rules out an overshoot, and the largest one here is
  0. It is counted as within the paper's bound.
- **Student-t mapping.** The paper does not specify the treatment of years with K ≤ 3; they take
  the Gaussian value (4 years).
- **Break point near p\* = 0.1.** The neighbourhood is not specified by the paper (see the
  experiment above).
- **Volatility filters.** EWMA and rolling filters use a zero mean, and the EWMA starts from the
  `arch` package's exponentially weighted backcast. The paper does not specify either choice.
- **Constrained refits.** The persistence measure (α + γ/2 + β) and the construction that holds
  the fitted long-run variance are interpretations; the paper does not specify them.
- **Table 4 counts.** Counts at the constrained half-lives differ from the paper's by up to 2
  years and the too-thin count is not constant. Re-simulating the t null moves individual counts by
  at most one year and leaves the too-fat count at persistence 0.98 at 7, against 9 in the paper.
  The cause of the difference was not identified.

## Not reproduced

- Table 4 and Section 8: the statement that the number of too-thin years is the same at every
  half-life. The counts here are 12 to 14. All other tables, figures and numerical results
  compared above are reproduced or partially reproduced.
