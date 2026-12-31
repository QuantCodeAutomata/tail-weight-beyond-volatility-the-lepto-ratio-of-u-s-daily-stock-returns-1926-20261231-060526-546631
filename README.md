# Tail Weight Beyond Volatility: The Lepto Ratio of U.S. Daily Stock Returns, 1926-2026

Replication of V. Polimenis (IoBA Karachi), *Tail Weight Beyond Volatility: The Lepto Ratio of
U.S. Daily Stock Returns, 1926-2026*, arXiv:2612.48842v1, November 2026
(<https://arxiv.org/abs/2612.48842>).

The lepto ratio is the share of a sample's variance that the best single binary split of the
sorted sample cannot remove. The repository measures it on 100 fiscal years of daily U.S.
market excess returns and reproduces Tables 1-4 and Figures 1-3 of the paper.
Findings, verdicts and deviations are in [results/RESULTS.md](results/RESULTS.md).

## Data

Daily `Mkt-RF` from the Fama/French 3 Factors [Daily] file of
[Kenneth French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
1 July 1926 to 30 June 2026 (26,274 days). The archive is downloaded on first use and cached in
`/tmp/lepto_ratio_cache`, outside the repository. No API key is needed; the keys listed in
`.env.example` are not read by the code.

## Usage

Python 3.12, from the repository root:

```bash
pip install -r requirements.txt
./reproduce.sh                        # tests and all experiments

python -m pytest                      # all tests
python -m pytest -m "not market_data" # tests that need no download
python -m exp.exp1                    # one experiment
```

| Command | Experiment | Paper |
|---|---|---|
| `python -m exp.exp1` | Annual 1-bit lepto-regression, fiscal years 1926-2025 | Table 1 |
| `python -m exp.exp2` | Gaussian benchmark, finite-sample bias, Geary bound | Lemmas 1 and 2 |
| `python -m exp.exp3` | What explains the annual lepto ratio | Table 2, Figures 1 and 2 |
| `python -m exp.exp4` | GARCH-normal and GJR-GARCH-t standardization | Table 3 |
| `python -m exp.exp5` | EWMA and rolling 21-day standardization | Table 3 |
| `python -m exp.exp6` | Tail shape over time, constrained half-life refits | Table 4, Figure 3 |
| `python -m exp.exp7` | Pooled versus annual ratios, cumulance decomposition | Section 8 |

Every experiment runs in the configuration of the paper. Each writes its aggregate tables and
figures to `results/`, including `expN_comparison.csv` with the columns
`quantity, paper, replicated, verdict`.

## Layout

- `src/`: lepto-regression, annual statistics, simulations, volatility filters, inference.
  All parameters are in `src/config.py`.
- `data/`: the factor-file loader and the pseudorandom sample generator.
- `exp/`: one script per experiment.
- `tests/`: unit tests and experiment tests on a ten-year slice.
- `results/`: aggregate tables, figures and the report.
