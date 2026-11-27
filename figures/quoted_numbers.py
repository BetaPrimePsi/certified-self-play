"""Every number quoted in the text of the paper's experiments section, computed from results/."""

import numpy as np

from common import OUT, RESULTS, load
from x2_analysis import ENVS, ledger_summary, rho_table

LINES = []


def say(*parts):
    LINES.append(" ".join(str(p) for p in parts))


def x1():
    d = load("x1.json")
    say("## X1")
    say("prior rounds to learn the structured program:", d["prior_t_struct"])
    cells = d["sweep"]
    say("minimum over cells of the late noise-win rate:", round(min(np.mean([r["win_late"] for r in c["runs"]]) for c in cells), 4))
    for lo, hi in [(0, 3), (3, 30), (30, 300), (300, np.inf)]:
        ts = np.array([r["t_struct"] if r["t_struct"] is not None else np.inf for c in cells if lo <= c["kappa"] < hi for r in c["runs"]])
        say(f"kappa in [{lo}, {hi}): runs {len(ts)}, median rounds {np.median(ts)}, slower than prior {np.mean(ts > d['prior_t_struct']):.2f},"
            f" not learned {np.mean(np.isinf(ts)):.2f}")
    for B in (8, 32, 128):
        rs = [r for c in cells if c["B"] == B for r in c["runs"]]
        absorbed = [r for r in rs if r["first_struct"] != 1]
        low = [(r, c) for c in cells if c["B"] == B and c["kappa"] >= 1e3 for r in c["runs"]]
        t_abs = [r["t_struct"] if r["t_struct"] is not None else np.inf for r, _ in low if r["first_struct"] != 1]
        t_ok = [r["t_struct"] if r["t_struct"] is not None else np.inf for r, _ in low if r["first_struct"] == 1]
        say(f"B={B}: first batch without structured execution in {len(absorbed)}/{len(rs)} = {len(absorbed) / len(rs):.2f}"
            f" (rate {(1 - d['config']['alpha']) ** B:.3g}); kappa>=1e3 median rounds absorbed {np.median(t_abs) if t_abs else None},"
            f" others {np.median(t_ok)}; predicted escape {d['predicted_escape'][str(B)]:.0f}")


def x2():
    say("## X2")
    data = {e: load(f"x2_{e}.json") for e in ENVS}
    for e, d in data.items():
        t = rho_table(d)
        for m in ("certified f=1/4", "certified exact", "paper") + (("lookahead",) if e == "stepping" else ()):
            say(f"{e} {m}: pooled rho {np.round(t[m]['pooled'], 2)}, per-seed minimum {np.round(np.nanmin(t[m]['per_seed'], 0), 2)}")
        for m in ("paper", "certified point estimates"):
            say(f"{e} {m}: mean generator mass on noise {np.mean([r['noise_mass'] for r in d['methods'][m]]):.3f}")
    n_runs, mins = 0, {}
    for e, d in data.items():
        for m, v in ledger_summary(d).items():
            n_runs += len(d["methods"][m])
            mins[v["alpha"]] = min(mins.get(v["alpha"], 1.0), v["min_ratio"])
            say(f"{e} {m}: min E/C {v['min_ratio']:.3f}, violations {v['violations']}, kept {v['kept']}/{v['tried']},"
                f" stalled {v['stalled']}, steered {v['steer']:.3f}, median steering ratio {v['s_median']}, final E/C {v['final_ratio']:.2f}")
    say("ledger runs:", n_runs, "smallest min E/C by alpha:", {a: round(x, 3) for a, x in sorted(mins.items())})
    budget = data["junk"]["config"]["budget"]
    for e, d in data.items():
        for m in d["methods"]:
            if "audit" not in d["methods"][m][0]:
                continue
            starts = [r["audit"]["trials"][0]["compute"] - r["audit"]["trials"][0]["cost"] for r in d["methods"][m] if r["audit"]["trials"]]
            say(f"{e} {m}: first trial starts at compute/budget min {min(starts) / budget:.3f}, median {np.median(starts) / budget:.3f}")
    for e in ("junk", "structure"):
        for m in ("ledger(certified) a=0.1", "ledger(paper) a=0.1"):
            for kept in (True, False):
                mix = [t["mix"] for r in data[e]["methods"][m] for t in r["audit"]["trials"] if t["kept"] == kept]
                avg = {k: round(float(np.mean([x[k] for x in mix])), 2) for k in mix[0]} if mix else None
                say(f"{e} {m} {'kept' if kept else 'reverted'}: {len(mix)} trials, mean mix {avg}")


def x3():
    say("## X3")
    runs = []
    for f in sorted(RESULTS.glob("x3_*.json")):
        if f.name not in ("x3_regimes.json", "x3_snr.json"):
            runs += load(f.name)["runs"]
    for m in sorted({r["method"] for r in runs}):
        rr = [r for r in runs if r["method"] == m]
        line = f"{m}: final excess {np.mean([r['log'][-1]['excess'] for r in rr]):.3f}"
        if "mass" in rr[0]:
            avg = [{k: np.mean([b[k] for b in r["mass"]]) for k in r["mass"][0]} for r in rr]
            line += ", mean mass per seed " + "; ".join(", ".join(f"{k} {v:.2f}" for k, v in a.items()) for a in avg)
            peak = max(max(b["noise"] for b in r["mass"]) for r in rr)
            line += f", peak uniform mass (50-step averages) {peak:.2f}"
        if "trials" in rr[0]:
            line += f", trials kept {sum(t['kept'] for r in rr for t in r['trials'])}/{sum(len(r['trials']) for r in rr)}"
        say(line)
    cert = [r for r in runs if r["method"] == "certified"]
    uniform = np.mean([[b["noise"] for b in r["mass"]] for r in cert], 0)
    smooth = np.convolve(uniform, np.ones(4) / 4, mode="valid")
    say(f"certified: peak of the seed-averaged uniform mass, smoothed as in the figure, {smooth.max():.2f}")
    snr = load("x3_snr.json")
    for s, d in snr.items():
        say(f"seed {s} single-refresh estimates: " + "; ".join(f"{t} mean {v['mean']:.3f} sd {v['sd_single']:.3f}" for t, v in d.items()))
    sc = (2 * 64 + 16) * 3.0 / 10
    say(f"scoring compute per learner step: {sc:.1f} against {32 * 3.0:.0f}, ratio {sc / 96:.2f}")


def x4():
    say("## X4")
    d = load("x4.json")
    unit = d["config"]["B"] * 3.0
    for r in d["runs"]:
        lab = np.array(r["labels"])
        hits = [None if h is None else round(h / unit) for h in r["hit_stair"]]
        tgt = None if r["hit_target"] is None else round(r["hit_target"] / unit)
        learned = [str(l) for l, a in zip(lab, r["acc"][-1]) if a >= d["config"]["threshold"]]
        stair_mass = np.mean([m.get("stair", 0.0) for m in r["mass"]])
        say(f"staircase={r['staircase']} {r['method']} seed {r['seed']}: stair steps {hits}, target {tgt}, learned at end {learned},"
            f" mass on stairs {stair_mass:.2f}, final excess {r['excess'][-1]:.4f}")


def main():
    x1()
    x2()
    x3()
    x4()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "quoted_numbers.txt").write_text("\n".join(LINES) + "\n")
    print("\n".join(LINES))


if __name__ == "__main__":
    main()
