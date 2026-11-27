"""Figure 2 and Table 1 (X1)."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import COLORS, MUTED, OUT, TEXT_WIDTH, load, save

BLUES = {8: "#9cc3ee", 32: "#2a78d6", 128: "#123d73"}


def smooth(trace, k=5):
    """Trailing mean over k points of a trace that is already averaged over 10 rounds."""
    c = np.cumsum(np.concatenate([[0.0], trace]))
    i = np.arange(1, len(trace) + 1)
    lo = np.maximum(0, i - k)
    return (c[i] - c[lo]) / (i - lo)


def main():
    d = load("x1.json")
    rounds, prior_t = d["config"]["rounds"], d["prior_t_struct"]
    fig = plt.figure(figsize=(TEXT_WIDTH, 4.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.55, wspace=0.32)
    ax = fig.add_subplot(gs[0, :2])
    rng = np.random.default_rng(0)
    for cell in d["sweep"]:
        B, k = cell["B"], cell["kappa"]
        ts = np.array([r["t_struct"] if r["t_struct"] is not None else np.nan for r in cell["runs"]], float)
        jitter = np.exp(rng.uniform(-0.08, 0.08, len(ts)))
        ok = ~np.isnan(ts)
        ax.scatter(k * jitter[ok], ts[ok], s=7, color=BLUES[B], alpha=0.75, lw=0)
        ax.scatter(k * jitter[~ok], np.full((~ok).sum(), rounds * 1.6), s=10, marker="v", color=BLUES[B], lw=0)
    ax.axhline(prior_t, color=COLORS["prior"], lw=1.0, ls="--")
    ax.text(0.45, prior_t * 1.15, "prior", color=COLORS["prior"], fontsize=7)
    ax.axhline(rounds, color=MUTED, lw=0.6)
    ax.text(2.5e5, rounds * 1.6, "not learned", color=MUTED, fontsize=7, va="center", ha="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.3, 1e6); ax.set_ylim(15, rounds * 2.6)
    ax.set_xlabel(r"$\kappa=\lambda B/(\eta s^2\sqrt{p})$")
    ax.set_ylabel("rounds to learn the\nstructured program")
    ax.legend([Line2D([], [], marker="o", ls="", color=BLUES[B], ms=4) for B in BLUES], [f"$B={B}$" for B in BLUES],
              loc="center right", ncol=1, handletextpad=0.2)
    ax.set_title("(a) the paper's reward across the control parameter", loc="left")

    ax = fig.add_subplot(gs[0, 2])
    cal = [c for c in d["calibration"] if c["n"] > 0]
    x = np.array([c["mean_bound"] for c in cal]); y = np.array([c["freq"] for c in cal]); n = np.array([c["n"] for c in cal])
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6)
    ax.scatter(x, y, s=8 + 40 * n / n.max(), color=COLORS["paper"], lw=0, zorder=3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.03)
    ax.set_xlabel("lower bound of Theorem 1")
    ax.set_ylabel("frequency noise wins")
    ax.set_title("(b) calibration", loc="left")

    cells = [(32, 64, 0.2), (32, 64, 1.0), (32, 256, 3.2)]
    for i, (B, p, s) in enumerate(cells):
        ax = fig.add_subplot(gs[1, i])
        for ref, col, lab in (("D", COLORS["paper"], "paper"), ("cert", COLORS["certified"], "certified")):
            traces = None
            for f in d["factorial"]:
                if (f["B"], f["p"], f["s"], f["ref"]) == (B, p, s, ref) and f["transform"] in ("abs1", ""):
                    traces = [r["struct_mass"] for r in f["runs"]]
            for t in d["traces"]:
                if (t["B"], t["p"], t["s"], t["ref"]) == (B, p, s, ref):
                    traces = t["struct_mass"]
            traces = np.array([smooth(t) for t in traces])
            x = 10 * (np.arange(traces.shape[1]) + 0.5)
            for tr in traces:
                ax.plot(x, tr, color=col, lw=0.6, alpha=0.35)
            ax.plot(x, np.median(traces, 0), color=col, lw=1.4, label=lab)
        ax.axhline(d["config"]["alpha"], color=COLORS["prior"], lw=0.8, ls="--")
        ax.set_xscale("log"); ax.set_xlim(5, rounds); ax.set_ylim(-0.02, 1.02)
        k = 32 / (0.1 * s ** 2 * np.sqrt(p))
        ax.set_title(f"({'cde'[i]}) $p={p}$, $s={s}$, $\\kappa\\approx{k:.0f}$", loc="left")
        ax.set_xlabel("round")
        if i == 0:
            ax.set_ylabel("generator mass on\nthe structured program")
        if i == 2:
            ax.legend(loc="upper right", handlelength=1.2)
    save(fig, "x1_collapse.pdf")

    names = {("D", "abs1"): r"\textsf{abs1}+\textsf{D} (base paper)", ("G", "abs1"): r"\textsf{abs1}+\textsf{G}",
             ("D", "sq2"): r"\textsf{sq2}+\textsf{D}", ("G", "sq2"): r"\textsf{sq2}+\textsf{G}",
             ("D", "sgn1"): r"\textsf{sgn1}+\textsf{D}", ("G", "sgn1"): r"\textsf{sgn1}+\textsf{G}", ("cert", ""): "certificate"}
    cells = []
    for f in d["factorial"]:
        if (f["B"], f["p"], f["s"]) not in cells:
            cells.append((f["B"], f["p"], f["s"]))
    lines = [r"\begin{tabular}{@{}l" + "cc" * len(cells) + "@{}}", r"\toprule"]
    lines.append(" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$p={p}$, $s={s:g}$}}" for _, p, s in cells) + r" \\")
    lines.append("".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(cells))))
    lines.append("reward & " + " & ".join(["rounds & noise wins"] * len(cells)) + r" \\")
    lines.append(r"\midrule")
    for key, name in names.items():
        row = [name]
        for cell in cells:
            f = next(f for f in d["factorial"] if (f["B"], f["p"], f["s"]) == cell and (f["ref"], f["transform"]) == key)
            ts = [r["t_struct"] if r["t_struct"] is not None else np.inf for r in f["runs"]]
            med = np.median(ts)
            row.append("never" if np.isinf(med) else f"{med:.0f}")
            row.append(f"{np.mean([r['win_late'] for r in f['runs']]):.2f}")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(OUT / "x1_factorial.tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
