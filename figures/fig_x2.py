"""Figures 3 and 4 and Table 2 (X2)."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from common import COLORS, MUTED, OUT, TEXT_WIDTH, load, save
from x2_analysis import ENVS, rho_table
from csp_path import metrics

TITLES = {"structure": "structure-rich", "junk": "junk-heavy", "noise": "noise-heavy", "stepping": "stepping stones"}
LINES = [
    ("prior", "prior", COLORS["prior"], "-"),
    ("paper", "paper", COLORS["paper"], "-"),
    ("certified exact", "certified, exact", COLORS["certified"], ":"),
    ("certified f=1/4", "certified", COLORS["certified"], "-"),
    ("heuristic", "heuristic gate", COLORS["heuristic"], "-"),
    ("ledger(certified) a=0.1", r"ledger, $\alpha=0.1$", COLORS["ledger"], "-"),
]
TABLE = [
    ("paper", "paper's reward"),
    ("certified f=1", r"certified, $f=1$"),
    ("certified f=1/4", r"certified, $f=1/4$"),
    ("certified f=1/16", r"certified, $f=1/16$"),
    ("certified f=1/4 diag", r"certified, $f=1/4$, diagonal $H$"),
    ("certified point estimates", "certified, point estimates"),
    ("certified exact", "certified, exact certificate (reference)"),
    ("per-step test", "per-step test"),
    ("heuristic", "heuristic gate"),
    ("ledger(certified) a=0.05", r"ledger (certified), $\alpha=0.05$"),
    ("ledger(certified) a=0.1", r"ledger (certified), $\alpha=0.1$"),
    ("ledger(certified) a=0.2", r"ledger (certified), $\alpha=0.2$"),
    ("ledger(paper) a=0.1", r"ledger (paper), $\alpha=0.1$"),
    ("prior (replicate)", "prior, independent run"),
]


def curves(data):
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH, 1.95), sharey=False)
    for ax, env in zip(axes, ENVS):
        d = data[env]
        grid = np.array(d["grid"]) / d["config"]["budget"] * d["config"]["steps"]
        for key, lab, col, ls in LINES:
            runs = d["methods"][key]
            mean = np.mean([np.array(r["curve"]) / r["excess0"] for r in runs], 0)
            ax.plot(grid[1:], mean[1:], color=col, ls=ls, lw=1.2 if key != "prior" else 1.0, label=lab)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0, d["config"]["steps"])
        ax.set_title(TITLES[env], loc="left")
        ax.set_xlabel("compute (prior steps)")
        for f in (1 / 16, 1 / 4, 1 / 2):
            ax.axvline(f * d["config"]["steps"], color=MUTED, lw=0.4, ls=":")
    axes[0].set_ylabel("excess prior risk\n(fraction of initial)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, -0.1))
    fig.subplots_adjust(wspace=0.38)
    save(fig, "x2_curves.pdf")


def audit(data):
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axes[0]
    shades = {0.05: "#7fd3b4", 0.1: "#1baf7a", 0.2: "#0b5e40"}
    for i, env in enumerate(ENVS):
        for j, a in enumerate((0.05, 0.1, 0.2)):
            runs = data[env]["methods"][f"ledger(certified) a={a}"]
            mins = [min(e / c for c, e in r["audit"]["path"] if c > 0) for r in runs]
            x = i + (j - 1) * 0.22
            ax.scatter(np.full(len(mins), x), mins, s=9, color=shades[a], lw=0, label=rf"$\alpha={a}$" if i == 0 else None, zorder=3)
            ax.plot([x - 0.09, x + 0.09], [1 - a, 1 - a], color=shades[a], lw=1.2)
    ax.set_xticks(range(len(ENVS)))
    ax.set_xticklabels([TITLES[e] for e in ENVS])
    ax.set_ylabel("min over blocks of\nequivalent / actual compute")
    ax.set_ylim(0.75, 1.02)
    ax.legend(loc="lower left", ncol=3, handletextpad=0.1, columnspacing=0.8)
    ax.set_title("(a) Theorem A along every run (bars: $1-\\alpha$)", loc="left")
    ax = axes[1]
    labels = ["structure", "memorization", "noise"]
    cols = {"structure": COLORS["certified"], "memorization": "#9cc3ee", "noise": COLORS["paper"]}
    bars = []
    for env in ("junk", "structure"):
        for key, name in (("ledger(certified) a=0.1", "cert."), ("ledger(paper) a=0.1", "paper")):
            for kept in (True, False):
                mix = [t["mix"] for r in data[env]["methods"][key] for t in r["audit"]["trials"] if t["kept"] == kept]
                n = len(mix)
                vals = [np.mean([m[l] for m in mix]) if n else 0.0 for l in labels]
                bars.append((f"{name}\n{'kept' if kept else 'rev.'}", vals, n, env))
    x = np.arange(len(bars)) + np.repeat([0, 0.6], 4)
    bottom = np.zeros(len(bars))
    for k, l in enumerate(labels):
        v = np.array([b[1][k] for b in bars])
        ax.bar(x, v, bottom=bottom, width=0.7, color=cols[l], label=l, edgecolor="white", lw=0.6)
        bottom += v
    for xi, b in zip(x, bars):
        ax.text(xi, 1.02, str(b[2]), ha="center", fontsize=6, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars], fontsize=5.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("mean generator mass\nduring the trial")
    ax.text(1.5, -0.42, "junk-heavy", ha="center", transform=ax.get_xaxis_transform(), fontsize=7)
    ax.text(6.1, -0.42, "structure-rich", ha="center", transform=ax.get_xaxis_transform(), fontsize=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.5), ncol=3, fontsize=6.5)
    ax.set_title("(b) what the ledger kept", loc="left")
    ax.grid(False)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "x2_audit.pdf")


def table(data):
    rows = []
    for key, name in TABLE:
        cells = []
        for env in ENVS:
            t = rho_table(data[env])[key]
            u4 = metrics.risk_weighted(t["per_seed"].ravel(), 4)
            cells.append(" & ".join(fmt(v) for v in t["pooled"]) + f" & {u4:.2f}")
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    head = [r"\begin{tabular}{@{}l cccc cccc cccc cccc@{}}", r"\toprule",
            r"& \multicolumn{4}{c}{structure-rich} & \multicolumn{4}{c}{junk-heavy} & \multicolumn{4}{c}{noise-heavy} & \multicolumn{4}{c}{stepping stones}\\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(l){14-17}",
            "method" + r" & $\frac C{16}$ & $\frac C4$ & $\frac C2$ & $U_4$" * 4 + r"\\", r"\midrule"]
    with open(OUT / "x2_table.tex", "w") as fh:
        fh.write("\n".join(head + rows + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def fmt(v):
    return "--" if np.isnan(v) else f"{v:.2f}"


def main():
    data = {env: load(f"x2_{env}.json") for env in ENVS}
    curves(data)
    audit(data)
    table(data)


if __name__ == "__main__":
    main()
