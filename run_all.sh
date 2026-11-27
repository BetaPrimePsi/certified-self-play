#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest -q tests
cd experiments
python x1_collapse.py
python tuning.py grid
python tuning.py stratify
python tuning.py summary
python x2_race.py structure junk noise stepping
python x3_markov.py regimes
python x3_markov.py snr
python x3_markov.py "prior,certified,ledger(certified)"
python x3_markov.py "paper,ledger(paper),certified-avg"
python x4_parity.py
cd ..
./make_figures.sh