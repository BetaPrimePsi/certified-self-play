#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/figures"
python fig_x1.py
python fig_x2.py
python fig_x3.py
python fig_x4.py
python quoted_numbers.py