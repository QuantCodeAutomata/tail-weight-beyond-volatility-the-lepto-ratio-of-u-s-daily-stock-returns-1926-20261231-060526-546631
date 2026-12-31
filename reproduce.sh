#!/usr/bin/env bash
# Run the tests and every experiment from the repository root.
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest
for experiment in exp1 exp2 exp3 exp4 exp5 exp6 exp7; do
    python -m "exp.${experiment}"
done
