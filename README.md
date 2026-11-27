# Certified self-play

Code for the report "Certified progress keeps zero-data self-play from collapsing" (CS 886, Fall 2026). No data need to be downloaded, because every experiment generates its own data from fixed seeds. The code was designed to be run on a CPU, so no native GPU support is available. The reported results were all generated on a 2-core CPU.

## Setup

With Python 3.13, from this folder:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, run the commands in Git Bash, create the environment with `python -m venv .venv` and activate it with `source .venv/Scripts/activate`. All later commands assume the environment is active.

## Quick check

Run the tests and rebuild every figure, table and quoted number in the report from the saved results in `results/`. This takes a few minutes.

```
python -m pytest -q tests
./make_figures.sh
```

The outputs are written to `figures/pdf/`.

## Full rerun

```
./run_all.sh
```

This reruns every experiment, then rebuilds the figures, overwriting `results/` and `figures/pdf/`. It takes about four hours on 2 CPU cores. Rerun results should match the saved ones, except that X3 may differ in the last reported decimals on a different machine.

To rerun one experiment, run its command from `experiments/` and then `./make_figures.sh`:

| In the report | Command (in `experiments/`) | Results |
|---|---|---|
| X1: Figure 2, Table 1 | `python x1_collapse.py` | `x1.json` |
| X2: Figures 3–4, Table 2 | `python x2_race.py structure junk noise stepping` | `x2_<env>.json` |
| X3: Figure 5, Tables 3–4 | `python x3_markov.py regimes`, `python x3_markov.py snr`, `python x3_markov.py "prior,certified,ledger(certified)"`, `python x3_markov.py "paper,ledger(paper),certified-avg"` | `x3_*.json` |
| X4: Figure 6 | `python x4_parity.py` | `x4.json` |
| Appendix D: tuning and stratification | `python tuning.py grid`, `python tuning.py stratify`, `python tuning.py summary` | `tuning_*.json`, `tuning_summary.txt` |

## Layout

| Path | Contents |
|---|---|
| `csp/env.py` | Linear and bilinear residual programs with Gaussian tapes, with exact risk, gradients and curvature |
| `csp/cost.py` | Compute model in forward-pass units |
| `csp/rewards.py` | Gibbs tilt, learning-progress reward and its factorial variants, split-execution certificate, exact certificate, lower-confidence scores, order-2 unlock bonus |
| `csp/run.py` | Trainer with compute accounting, and the methods: prior, steered, per-step test, heuristic gate and the conservative ledger (Algorithm 1) |
| `csp/metrics.py` | Smoothed curves, efficiency at fixed risk levels, risk-weighted efficiency |
| `csp/parity.py` | Sparse-parity pool with a staircase, shared-layer learner, certified and learning-progress scorers, label-using curriculum |
| `csp/markov.py` | Markov-source pool with exact mixture Bayes predictor, small transformer, certified and learning-progress scorers, ledger |
| `experiments/` | One script per experiment, writing JSON to `results/` |
| `figures/` | One script per figure group, plus `quoted_numbers.py`, writing to `figures/pdf/` |
| `tests/` | Unit tests of the estimators, the ledger invariant and the testbeds |