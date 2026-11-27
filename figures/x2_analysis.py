"""Efficiency ratios and ledger audits for X2, shared by fig_x2.py and quoted_numbers.py."""

import numpy as np

from common import load
from csp_path import metrics

ENVS = ["structure", "junk", "noise", "stepping"]
FRACTIONS = (1 / 16, 1 / 4, 1 / 2)


def rho_table(d):
    """Per-seed and seed-averaged efficiency ratios at the three checkpoints."""
    grid = np.array(d["grid"])
    budget = d["config"]["budget"]
    prior = d["methods"]["prior"]
    out = {}
    for m, runs in d["methods"].items():
        per_seed = []
        for pr, r in zip(prior, runs):
            pc = (grid, np.array(pr["curve"]))
            lv = metrics.targets(pc, [f * budget for f in FRACTIONS], 0.0)
            per_seed.append([x for x, _ in metrics.efficiency(pc, (grid, np.array(r["curve"])), lv, 0.0, budget)])
        mean_prior = np.mean([np.array(p["curve"]) / p["excess0"] for p in prior], 0)
        mean_m = np.mean([np.array(r["curve"]) / r["excess0"] for r in runs], 0)
        pc = (grid, mean_prior)
        lv = metrics.targets(pc, [f * budget for f in FRACTIONS], 0.0)
        pooled = [x for x, _ in metrics.efficiency(pc, (grid, mean_m), lv, 0.0, budget)]
        out[m] = dict(per_seed=np.array(per_seed), pooled=np.array(pooled))
    return out


if __name__ == "__main__":
    for env in ENVS:
        try:
            d = load(f"x2_{env}.json")
        except FileNotFoundError:
            continue
        t = rho_table(d)
        print(f"\n[{env}]  pooled rho at C/16, C/4, C/2 | per-seed median | min | U0 U1 U4")
        for m, v in t.items():
            ps = v["per_seed"].ravel()
            U = [metrics.risk_weighted(ps, lam) for lam in (0, 1, 4)]
            extra = ""
            runs = d["methods"][m]
            if "kept" in runs[0]:
                extra = f" kept {np.mean([r['kept'] for r in runs]):.1f}/{np.mean([r['tried'] for r in runs]):.1f} steer {np.mean([r['steer_fraction'] for r in runs]):.2f}"
                eqc = [min(e / c for c, e in r["audit"]["path"] if c > 0) for r in runs]
                extra += f" min E/C {np.min(eqc):.3f}"
            if "noise_mass" in runs[0]:
                extra += f" noise {np.mean([r['noise_mass'] for r in runs]):.3f}"
            print(f"  {m:26s} {np.round(v['pooled'], 2)} | {np.round(np.nanmedian(v["per_seed"], 0), 2)} | {np.round(np.nanmin(v["per_seed"], 0), 2)} | {U[0]:.2f} {U[1]:.2f} {U[2]:.2f}{extra}")


def ledger_summary(d):
    out = {}
    for m, runs in d["methods"].items():
        if "audit" not in runs[0]:
            continue
        a = float(m.split("a=")[1])
        mins = [min(e / c for c, e in r["audit"]["path"] if c > 0) for r in runs]
        kept = [t for r in runs for t in r["audit"]["trials"] if t["kept"]]
        stalled = [t for t in kept if t["pi"] is not None and t["pi"] <= 0]
        ratio = [t["delta"] / (t["pi"] * t["cost"]) for t in kept if t["pi"] is not None and t["pi"] > 0]
        final = [r["audit"]["path"][-1][1] / r["audit"]["path"][-1][0] for r in runs]
        out[m] = dict(alpha=a, min_ratio=min(mins), violations=sum(x < 1 - a for x in mins), kept=len(kept),
                      tried=sum(len(r["audit"]["trials"]) for r in runs), stalled=len(stalled),
                      steer=float(np.mean([r["steer_fraction"] for r in runs])),
                      s_median=float(np.median(ratio)) if ratio else None, final_ratio=float(np.mean(final)))
    return out
