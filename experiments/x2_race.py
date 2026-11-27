"""X2 (Section 9.2): equal-compute race in four linear-Gaussian environments. Writes results/x2_<env>.json."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csp.cost import CostModel
from csp.env import multi_program
from csp.metrics import smoothed
from csp.run import Proposal, Trainer

OUT = Path(__file__).resolve().parents[1] / "results"

ETA, B, BETA, REFRESH, STEPS, SEEDS = 0.1, 48, 0.3, 8, 4000, 8
CM = CostModel()
BUDGET = CM.learner_step(B) * STEPS
GRID = np.linspace(0.0, BUDGET, 401)
WINDOW = BUDGET / 50
AUDIT_ROLLOUTS = 32

ENVS = {
    "structure": dict(mass=(0.6, 0.2, 0.2)),
    "junk": dict(mass=(0.1, 0.1, 0.8), s_noise=0.1),
    "noise": dict(mass=(0.1, 0.1, 0.8), s_noise=1.0),
    "stepping": dict(mass=(0.3, 0.2, 0.29), n_stone=4, mass_stone=0.01, mass_target=0.2),
}


def certified(frac=0.25, curvature="exact", kind="certified", horizon=0, n_targets=2):
    return Proposal(kind, ETA, B, BETA, CM, curvature=curvature, smoothing=0.5, lcb=2.0, frac=frac, replicates=2,
                    prior_batch=16, horizon=horizon, n_targets=n_targets)


def paper():
    return Proposal("paper", ETA, B, BETA, CM)


METHODS = {
    "prior": lambda T: T.run_prior(),
    "prior (replicate)": None,
    "paper": lambda T: T.run_steered(paper(), REFRESH),
    "certified f=1": lambda T: T.run_steered(certified(1.0), REFRESH),
    "certified f=1/4": lambda T: T.run_steered(certified(0.25), REFRESH),
    "certified f=1/16": lambda T: T.run_steered(certified(1 / 16), REFRESH),
    "certified f=1/4 diag": lambda T: T.run_steered(certified(0.25, "diag"), REFRESH),
    "certified point estimates": lambda T: T.run_steered(Proposal("certified", ETA, B, BETA, CM, frac=0.25, prior_batch=16), REFRESH),
    "certified exact": lambda T: T.run_steered(Proposal("exact", ETA, B, BETA, CM, frac=0.25, replicates=2, prior_batch=16), REFRESH),
    "per-step test": lambda T: T.run_pertest(certified(0.25), REFRESH),
    "heuristic": lambda T: T.run_heuristic(certified(0.25), REFRESH),
    "ledger(certified) a=0.05": lambda T: T.run_ledger(certified(0.25), REFRESH, alpha=0.05, audit=True),
    "ledger(certified) a=0.1": lambda T: T.run_ledger(certified(0.25), REFRESH, alpha=0.1, audit=True),
    "ledger(certified) a=0.2": lambda T: T.run_ledger(certified(0.25), REFRESH, alpha=0.2, audit=True),
    "ledger(paper) a=0.1": lambda T: T.run_ledger(paper(), REFRESH, alpha=0.1, audit=True),
}
STEPPING_ONLY = {
    "lookahead": lambda T: T.run_steered(certified(0.25, kind="lookahead", horizon=100), REFRESH),
    "ledger(lookahead) a=0.1": lambda T: T.run_ledger(certified(0.25, kind="lookahead", horizon=100), REFRESH, alpha=0.1, audit=True),
}


def on_grid(curve):
    c, e = smoothed(curve, WINDOW)
    return np.interp(GRID, c, e).tolist()


def prior_rate(env, th, seed):
    """Monte Carlo estimate of the prior's expected progress per unit compute over one block from th."""
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(AUDIT_ROLLOUTS):
        t = th.copy()
        for _ in range(50):
            idx = rng.choice(env.K, size=B, p=env.g0)
            t = t - ETA * env.exec_gradients(t, idx, rng).mean(0)
        gains.append(env.excess(th) - env.excess(t))
    return float(np.mean(gains)) / (50 * CM.learner_step(B))


def audit(env, events, seed):
    """Equivalent and actual compute after every block, with the true progress and prior rate of kept trials.

    A kept trial is worth delta / pi units of prior compute, where pi is the prior's expected progress
    per unit compute from the trial's start.  When pi is not positive the prior is stalled there and
    a kept trial with delta >= 0 is credited its own compute.
    """
    labels = np.unique(env.labels)
    out, eq, trials = [], 0.0, []
    for k, ev in enumerate(events):
        if ev["kind"] == "prior":
            eq += ev["equivalent"]
        else:
            pi = prior_rate(env, ev["start"], 10_000 * seed + k) if ev["kept"] else None
            if ev["kept"]:
                eq += ev["delta"] / pi if pi > 0 else (ev["cost"] if ev["delta"] >= 0 else 0.0)
            trials.append(dict(compute=ev["compute"], kept=ev["kept"], delta=ev["delta"], lo=ev["lo"], pi=pi, pi_ucb=ev["pi_ucb"],
                               cost=ev["cost"], credit=ev["credit"],
                               mix={str(l): float(ev["mix"][env.labels == l].sum()) for l in labels}))
        out.append((ev["compute"], eq))
    return dict(path=out, trials=trials)


def run_env(name):
    kw = ENVS[name]
    methods = dict(METHODS, **(STEPPING_ONLY if name == "stepping" else {}))
    res = {m: [] for m in methods}
    labels = None
    for seed in range(SEEDS):
        env = multi_program(np.random.default_rng(seed), **kw)
        labels = sorted(set(env.labels.tolist()))
        for m, f in methods.items():
            T = Trainer(env, seed, BUDGET, ETA, B, CM)
            if m == "prior (replicate)":
                T = Trainer(env, 1000 + seed, BUDGET, ETA, B, CM).run_prior()
            else:
                T = f(T)
            rec = dict(seed=seed, curve=on_grid(T.clock.curve()), excess0=env.excess(np.zeros(env.p)),
                       final_by_label=T.env.excess_by_label(T.th))
            if "noise_mass" in T.info:
                rec["noise_mass"] = float(T.info["noise_mass"].mean())
            if "accept_rate" in T.info:
                rec["accept_rate"] = T.info["accept_rate"]
            if "events" in T.info:
                rec.update(kept=T.info["kept"], tried=T.info["tried"], steer_fraction=T.info["steer_fraction"],
                           audit=audit(env, T.info["events"], seed))
            res[m].append(rec)
            print(name, seed, m, round(rec["curve"][-1], 5), flush=True)
    json.dump(dict(config=dict(eta=ETA, B=B, beta=BETA, refresh=REFRESH, steps=STEPS, seeds=SEEDS, budget=BUDGET, window=WINDOW,
                               env=kw, cost=CM.__dict__), grid=GRID.tolist(), labels=labels, methods=res),
              open(OUT / f"x2_{name}.json", "w"))


if __name__ == "__main__":
    for name in sys.argv[1:] or ENVS:
        run_env(name)
