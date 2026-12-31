"""Experiment parameters. Section numbers refer to Polimenis (2026), arXiv:2612.48842."""

# --- Data (Section 5) ---
# URL of the Fama/French 3 Factors [Daily] CSV archive (Section 5).
FRENCH_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)
# Directory outside the repository for the downloaded archive; not specified in the paper.
DATA_CACHE_DIR = "/tmp/lepto_ratio_cache"
# Timeout of the archive download in seconds; not specified in the paper.
DOWNLOAD_TIMEOUT_SECONDS = 120
# First and last calendar day of the sample (Section 5).
SAMPLE_START = "1926-07-01"
SAMPLE_END = "2026-06-30"
# First month of a fiscal year; years are labeled by their starting year (Section 5).
FISCAL_YEAR_START_MONTH = 7
# Whether annual skewness and excess kurtosis use the uncorrected 1/n moment ratios (scipy
# ``bias``). Not specified in the paper; its Table 1 matches the corrected estimators.
MOMENT_BIAS = False
# Directory of aggregate tables and figures; not specified in the paper.
RESULTS_DIR = "results"

# --- Simulation settings shared by the experiments ---
# Seed of numpy.random.default_rng; not specified in the paper.
SEED = 20260630
# Simulated samples per year length for the null distributions (Section 7).
NULL_SAMPLES = 10_000
# Maximum number of draws held in memory per simulation chunk; not specified in the paper.
SIMULATION_CHUNK_DRAWS = 2_500_000

# --- Gaussian benchmark, finite-sample bias, Geary bound (Sections 3-4) ---
# Length of one large N(0,1) sample for Lemma 1 (Section 2 quotes samples of 10 million).
LEMMA1_DRAWS = 10_000_000
# Number of independent large samples averaged for Lemma 1; not specified in the paper.
LEMMA1_REPETITIONS = 3
# Sample length of the finite-sample bias study (Section 4.1).
BIAS_LENGTH_PAPER = 250
# Sample length of the Polimenis (2025) comparison (Section 4.1).
BIAS_LENGTH_SMALL = 100
# Sample lengths showing convergence to the population value; not specified in the paper.
BIAS_CONVERGENCE_LENGTHS = (100, 250, 1_000, 10_000)
# Simulated samples per length (Section 4.1).
BIAS_SAMPLES = 10_000
# Draws per population simulation of uniform, Student-t and Laplace (Section 3).
POPULATION_DRAWS = 2_000_000
# Degrees of freedom of the population Student-t (Section 3).
POPULATION_T_DF = 6.0
# Grid of standardized split points for the analytical check of Appendix A; not specified.
LEMMA1_GRID_HALF_WIDTH = 3.0
LEMMA1_GRID_POINTS = 6001

# --- Determinants of the annual ratio (Section 6) ---
# Date of the crash removed in the single-day sensitivity (Section 4.3).
CRASH_DATE = "1987-10-19"
# Fiscal years quoted as furthest below the Geary bound (Section 6).
LOPSIDED_YEARS = (1929, 1987, 2019, 1948, 2017)
# Left share at which the standardized break point is compared with Phi^-1(p) (Section 6).
P_STAR_PROBE = 0.1
# Half-width of the p* neighbourhood of the probe; not specified in the paper.
P_STAR_PROBE_HALF_WIDTH = 0.03
# Alternative half-widths of the probe neighbourhood for the sensitivity table.
P_STAR_PROBE_SENSITIVITY_HALF_WIDTHS = (0.01, 0.02, 0.03, 0.05)
# Draws per Student-t population ratio in the kurtosis mapping (Section 3).
T_MAPPING_DRAWS = 2_000_000

# --- Volatility filters (Section 7) ---
# RiskMetrics decay factor (Section 7).
EWMA_LAMBDA = 0.94
# Window of the rolling standard deviation in trading days (Section 7).
ROLLING_WINDOW = 21
# Significance levels of the annual rejection counts (Table 3).
REJECTION_LEVELS = (0.05, 0.01)

# --- Model's own null and constrained refits (Sections 7-8) ---
# Two-sided significance level against the t null (Section 7).
T_NULL_LEVEL = 0.05
# Additional seeds of the t null, used to measure the simulation noise of the counts.
T_NULL_SENSITIVITY_SEEDS = (1, 2, 3, 4)
# Samples per year length of the high-precision t null, a check on the counts; not in the paper.
T_NULL_PRECISION_SAMPLES = 200_000
# Degrees of freedom of the t null reported in Section 7; used for the constrained refits.
T_NULL_DF_PAPER = 5.94
# Persistence of the constrained GJR-GARCH-t fits (dimensionless); Table 4 labels them by
# their half-lives of about 34, 13.5 and 6.6 trading days.
CONSTRAINED_PERSISTENCE = (0.98, 0.95, 0.90)
# Decades whose mean standardized ratio the paper quotes (Section 8).
QUOTED_DECADES = (1940, 1970)

# --- Pooled ratios (Section 8) ---
# Null samples at the pooled length; the paper does not specify the number.
POOLED_NULL_SAMPLES = 10_000
