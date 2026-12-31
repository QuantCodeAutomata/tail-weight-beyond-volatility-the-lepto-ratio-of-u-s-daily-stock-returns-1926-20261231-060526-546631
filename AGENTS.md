# Guide for coding agents and contributors

Replication of V. Polimenis, *Tail Weight Beyond Volatility: The Lepto Ratio of U.S. Daily Stock
Returns, 1926-2026* (arXiv:2612.48842v1, 2026): Tables 1-4 and Figures 1-3.

## Layout

- `src/lepto.py`: the 1-bit lepto-regression (optimal sorted split, 1/n variance).
- `src/annual.py`: July-June fiscal years, annual statistics, Table 1.
- `src/simulation.py`, `src/inference.py`: simulated nulls, rejection counts, paired tests.
- `src/determinants.py`: cross-year regressions, split geometry, Student-t mapping.
- `src/volatility.py`: GARCH, GJR-GARCH-t, constrained fits, EWMA and rolling filters.
- `src/pooled.py`: pooled ratios and the law of total cumulance.
- `src/report.py`, `src/paper_table3.py`: verdicts, output files, printed Table 3.
- `data/data_loader.py`: Fama/French daily factors. `data/generate_synthetic.py`: random draws.
- `exp/exp1.py` ... `exp/exp7.py`: experiments. `tests/`: pytest. `results/`: outputs.

## Commands (from the repository root)

```bash
pip install -r requirements.txt
python -m pytest
python -m pytest -m "not market_data"
./reproduce.sh
python -m exp.exp1   # likewise exp2 ... exp7; each runs the full paper configuration
```

## Conventions

- Parameters live only in `src/config.py`; printed paper values sit beside the experiment that
  compares against them.
- Data is read only through `data/`; downloads are cached outside the repository.
- Tests run on synthetic input or a ten-year slice of the factor file (marker `market_data`)
  and check properties of the method, not the reported numbers.
- The code reads no API key. Keys, if ever added, belong only in an uncommitted `.env`.
- Only aggregate tables and `.png` figures go to `results/`; never daily or annual series.
- A rerun overwrites the files in `results/`, but the numbers and verdicts in
  `results/RESULTS.md` must be checked against the new files and updated by hand.
