"""Choices made on the tuning seeds 100-103 of the X2 environments.

grid: the certified proposal's hyperparameters, selected by the mean over environments of U_4.
stratify: the ledger with and without stratified validation.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csp.env import multi_program
from csp.metrics import efficiency, risk_weighted, targets
from csp.run import Proposal, Trainer
from x2_race import B, BETA, BUDGET, CM, ENVS, ETA, REFRESH

OUT = Path(__file__).resolve().parents[1] / "results"
SEEDS = (100, 101, 102, 103)
WINDOW = BUDGET / 50
CHECKPOINTS = (BUDGET / 16, BUDGET / 4, BUDGET / 2)
GRID = list(itertools.product((0.3, 1.0), (0.5, 0.9), (0.25, 1 / 16), ("exact", "diag")))


def rhos(env, seed, method):
    prior = Trainer(env, seed, BUDGET, ETA, B, CM).run_prior().clock.curve()
    levels = targets(prior, CHECKPOINTS, WINDOW)
    T = method(Trainer(env, seed, BUDGET, ETA, B, CM))
    return [r for r, _ in efficiency(prior, T.clock.curve(), levels, WINDOW, BUDGET)], T


def grid(names):
    out = {}
    for name in names:
        for seed in SEEDS:
            env = multi_program(np.random.default_rng(seed), **ENVS[name])
            for beta, sm, f, curv in GRID:
                prop = Proposal("certified", ETA, B, beta, CM, curvature=curv, smoothing=sm, lcb=2.0, frac=f, replicates=2, prior_batch=16)
                r, _ = rhos(env, seed, lambda T: T.run_steered(prop, REFRESH))
                out.setdefault(name, {}).setdefault(str((beta, sm, f, curv)), []).append(r)
            print(name, seed, flush=True)
    return out


def stratify(names):
    out = {}
    for name in names:
        for seed in SEEDS:
            env = multi_program(np.random.default_rng(seed), **ENVS[name])
            for strat in (True, False):
                T2 = Trainer(env, seed, BUDGET, ETA, B, CM, stratify=strat)
                T2.run_ledger(Proposal("certified", ETA, B, BETA, CM, smoothing=0.5, lcb=2.0, frac=0.25, replicates=2, prior_batch=16),
                              REFRESH, alpha=0.1, audit=True)
                trials = [e for e in T2.info["events"] if e["kind"] == "trial"]
                out.setdefault(name, {}).setdefault(str(strat), []).append(dict(
                    kept=T2.info["kept"], tried=T2.info["tried"], se=[float(e["se"]) for e in trials],
                    delta=[float(e["delta"]) for e in trials]))
            print(name, seed, flush=True)
    return out


def summarize():
    g = json.load(open(OUT / "tuning_grid.json"))
    scores = {}
    for cfg in g[next(iter(g))]:
        per_env = [risk_weighted(np.array(g[e][cfg]).ravel(), 4) for e in g]
        scores[cfg] = (float(np.mean(per_env)), [round(x, 2) for x in per_env])
    best = max(scores, key=lambda c: scores[c][0])
    lines = [f"{cfg}: mean U_4 {s:.2f}, by environment {pe}" for cfg, (s, pe) in sorted(scores.items(), key=lambda kv: -kv[1][0])]
    lines.append(f"selected: {best}")
    s = json.load(open(OUT / "tuning_stratify.json"))
    for e, d in s.items():
        for strat, runs in d.items():
            se = np.concatenate([r["se"] for r in runs]) if any(r["se"] for r in runs) else np.array([np.nan])
            lines.append(f"{e} stratified={strat}: kept {sum(r['kept'] for r in runs)}/{sum(r['tried'] for r in runs)},"
                         f" median trial standard error {np.nanmedian(se):.2e}")
    (OUT / "tuning_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    part = sys.argv[1]
    names = sys.argv[2:] or list(ENVS)
    if part == "grid":
        json.dump(grid(names), open(OUT / "tuning_grid.json", "w"))
    elif part == "stratify":
        json.dump(stratify(names), open(OUT / "tuning_stratify.json", "w"))
    else:
        summarize()
