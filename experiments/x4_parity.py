"""X4 (Section 9.4): sparse-parity staircase with and without the stairs. Writes results/x4.json."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csp.parity import CertifiedScorer, CurriculumScorer, PaperScorer, ParityPool, ParityRun

OUT = Path(__file__).resolve().parents[1] / "results"

N, K_SPARSE, DISTRACTORS, WIDTH, LR, B, STEPS, SEEDS, REFRESH = 20, 6, 8, 256, 0.5, 64, 12000, 4, 10
BUDGET = STEPS * B * (ParityRun.FWD + ParityRun.BWD)
THRESHOLD = 0.95


def first_hit(log, j):
    for rec in log:
        if rec["acc"][j] >= THRESHOLD:
            return rec["compute"]
    return None


def true_values(R, n=8192):
    """First-order certificate eta <grad R, g_x> of every program from n executions each, on separate randomness."""
    gen = torch.Generator().manual_seed(R.t)
    g = torch.stack([R.grad(np.full(n, x), gen) for x in range(R.pool.K)])
    gR = (torch.as_tensor(R.pool.g0, dtype=g.dtype)[:, None] * g).sum(0)
    return (R.lr * g @ gR).tolist()


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    results = []
    for staircase in (True, False):
        for method in ("prior", "certified", "paper") + (("curriculum",) if staircase else ()):
            for seed in range(SEEDS):
                pool = ParityPool(N, K_SPARSE, DISTRACTORS, seed, staircase=staircase)
                R = ParityRun(pool, seed, BUDGET, WIDTH, LR, B)
                scorer = dict(prior=None, certified=CertifiedScorer(), paper=PaperScorer(), curriculum=CurriculumScorer(THRESHOLD))[method]
                R.run(scorer, REFRESH, probe=true_values if method == "curriculum" else None)
                classes = sorted(set(pool.labels.tolist()))
                mass = [{c: float(np.sum(np.array(rec["q"])[pool.labels == c])) for c in classes} for rec in R.log]
                rec = dict(staircase=staircase, method=method, seed=seed, labels=pool.labels.tolist(), g0=pool.g0.tolist(),
                           hit_target=first_hit(R.log, pool.target), hit_stair=[first_hit(R.log, j) for j in pool.stair],
                           compute=[r["compute"] for r in R.log], mass=mass, acc=[r["acc"] for r in R.log],
                           excess=[r["excess"] for r in R.log], excess_by_program=[r["excess_by_program"] for r in R.log[::10]])
                if method == "curriculum":
                    rec["values"] = R.probes
                if method == "certified":
                    rec["scores"] = [(t, {c: float(np.mean(s[pool.labels == c])) for c in classes}) for t, s in scorer.history[::10]]
                results.append(rec)
                print(staircase, method, seed, rec["hit_stair"], rec["hit_target"], {c: round(np.mean([m[c] for m in mass]), 3) for c in classes}, flush=True)
    json.dump(dict(config=dict(n=N, k=K_SPARSE, distractors=DISTRACTORS, width=WIDTH, lr=LR, B=B, steps=STEPS, seeds=SEEDS,
                               refresh=REFRESH, budget=BUDGET, threshold=THRESHOLD), runs=results),
              open(OUT / "x4.json", "w"))


if __name__ == "__main__":
    main()
