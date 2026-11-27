"""Figure 5 and Tables 3 and 4 (X3)."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from common import COLORS, OUT, TEXT_WIDTH, RESULTS, load, save
from csp_path import metrics

METHODS = [("prior", "prior", COLORS["prior"]), ("paper", "paper", COLORS["paper"]), ("certified", "certified", COLORS["certified"]),
           ("certified-avg", "certified, smoothing 0.9", "#123d73"),
           ("ledger(certified)", "ledger (certified)", COLORS["ledger"]), ("ledger(paper)", "ledger (paper)", "#0b5e40")]
TYPES = ["icl", "chain", "noise"]
TYPE_NAMES = {"icl": "in-context", "chain": "chain", "noise": "uniform"}
FRACTIONS = (1 / 16, 1 / 4, 1 / 2)


def runs():
    out = []
    for f in sorted(RESULTS.glob("x3_*.json")):
        if f.name in ("x3_regimes.json", "x3_snr.json"):
            continue
        d = load(f.name)
        out += d["runs"]
        cfg = d["config"]
    return out, cfg


def curve(r):
    return np.array([l["compute"] for l in r["log"]]), np.array([l["excess"] for l in r["log"]])


def efficiency_table(rs, cfg):
    budget = cfg["budget"]
    window = budget / 50
    seeds = sorted({r["seed"] for r in rs})
    grid = np.linspace(0, budget, 401)
    out = {}
    for m, _, _ in METHODS:
        per_seed, curves_m, curves_p = [], [], []
        for s in seeds:
            pr = next(r for r in rs if r["method"] == "prior" and r["seed"] == s)
            mr = next((r for r in rs if r["method"] == m and r["seed"] == s), None)
            if mr is None:
                continue
            pc, mc = curve(pr), curve(mr)
            lv = metrics.targets(pc, [f * budget for f in FRACTIONS], window)
            per_seed.append([x for x, _ in metrics.efficiency(pc, mc, lv, window, budget)])
            curves_p.append(np.interp(grid, *metrics.smoothed(pc, window)))
            curves_m.append(np.interp(grid, *metrics.smoothed(mc, window)))
        if not per_seed:
            continue
        pcm, mcm = (grid, np.mean(curves_p, 0)), (grid, np.mean(curves_m, 0))
        lv = metrics.targets(pcm, [f * budget for f in FRACTIONS], 0.0)
        pooled = [x for x, _ in metrics.efficiency(pcm, mcm, lv, 0.0, budget)]
        out[m] = dict(per_seed=np.array(per_seed), pooled=np.array(pooled), mean_curve=mcm)
    return out


def main():
    rs, cfg = runs()
    eff = efficiency_table(rs, cfg)
    unit = 32 * 3.0
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.15), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    ax = axes[0]
    for m, lab, col in METHODS:
        if m in eff:
            g, e = eff[m]["mean_curve"]
            ax.plot(g[1:] / unit, e[1:], color=col, lw=1.2, label=lab)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("compute (prior steps)")
    ax.set_ylabel("excess prior risk (nats)")
    ax.set_title("(a) prior risk", loc="left")

    ax = axes[1]
    width = 0.16
    present = [m for m, _, _ in METHODS if any(r["method"] == m for r in rs)]
    for i, m in enumerate(present):
        col = dict((a, c) for a, _, c in METHODS)[m]
        vals = [np.mean([r["log"][-1]["by_type"][t] for r in rs if r["method"] == m]) for t in TYPES]
        ax.bar(np.arange(3) + (i - (len(present) - 1) / 2) * width, vals, width=width * 0.9, color=col)
    ax.set_xticks(range(3))
    ax.set_xticklabels([TYPE_NAMES[t] for t in TYPES])
    ax.set_ylabel("final excess by type (nats)")
    ax.set_title("(b) where the risk is", loc="left")
    ax.grid(axis="x", visible=False)

    ax = axes[2]
    for m, ls in (("certified", "-"),):
        rr = [r for r in rs if r["method"] == m and "mass" in r]
        if not rr:
            continue
        for t, col in zip(TYPES, ("#2a78d6", "#9cc3ee", "#eb6834")):
            mass = np.mean([[b[t] for b in r["mass"]] for r in rr], 0)
            mass = np.convolve(mass, np.ones(4) / 4, mode="valid")
            ax.plot((np.arange(len(mass)) + 2) * 50, mass, color=col, ls=ls, lw=1.2, label=TYPE_NAMES[t])
    for t, col in zip(TYPES, ("#2a78d6", "#9cc3ee", "#eb6834")):
        prior_mass = {"icl": 0.25, "chain": 0.25, "noise": 0.5}[t]
        ax.axhline(prior_mass, color=col, lw=0.5, ls=":")
    ax.set_ylim(0, 1)
    ax.set_xlabel("learner step")
    ax.set_ylabel("generator mass")
    ax.set_title("(c) certified generator's mass", loc="left")
    ax.legend(fontsize=6, loc="upper right", handlelength=1.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, -0.06), fontsize=6.5)
    fig.subplots_adjust(wspace=0.42)
    save(fig, "x3_markov.pdf")

    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"method & $\rho$ at $\frac C{16}$, $\frac C4$, $\frac C2$ & $U_4$ & held-out $\mathrm{Dir}(0.05)$ & held-out $\mathrm{Dir}(3)$ & final excess\\", r"\midrule"]
    for m, lab, _ in METHODS:
        if m not in eff:
            continue
        rr = [r for r in rs if r["method"] == m]
        rho = ", ".join(f"{v:.2f}" for v in eff[m]["pooled"])
        u4 = metrics.risk_weighted(eff[m]["per_seed"].ravel(), 4)
        h1 = np.mean([r["held_out"]["0.05"] for r in rr])
        h2 = np.mean([r["held_out"]["3.0"] for r in rr])
        fin = np.mean([r["log"][-1]["excess"] for r in rr])
        lines.append(f"{lab} & {rho} & {u4:.2f} & {h1:.3f} & {h2:.3f} & {fin:.3f}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(OUT / "x3_table.tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")

    reg = load("x3_regimes.json")
    rows = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
            r"learner & programs & value $V_x$ & transfer $\kappa_x$ & noise ratio $\nu_x$ & noise dimension $p_x$\\", r"\midrule"]
    for key, name in (("bigram", "bigram table, $\\theta=0$"), ("transformer_t0", "transformer, step 0"), ("transformer_t500", "transformer, step 500")):
        for t in TYPES:
            vals = [e for s in reg for e in reg[s][key] if e["type"] == t]
            med = lambda f: np.median([e[f] for e in vals])
            rows.append(f"{name if t == TYPES[0] else ''} & {TYPE_NAMES[t]} & {sci(med('value'))} & {med('kappa'):.3f} & {sci(med('nu'))} & {med('dim'):.1f}" + r"\\")
        if key != "transformer_t500":
            rows.append(r"\addlinespace")
    rows += [r"\bottomrule", r"\end{tabular}"]
    with open(OUT / "x3_regimes.tex", "w") as fh:
        fh.write("\n".join(rows) + "\n")


def sci(v):
    e = int(np.floor(np.log10(abs(v)))) if v != 0 else 0
    return f"${v / 10 ** e:.1f}\\cdot10^{{{e}}}$" if abs(e) > 1 else f"{v:.2f}"


if __name__ == "__main__":
    main()
