"""Figure 6 (X4)."""

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, MUTED, TEXT_WIDTH, load, save

METHODS = [("prior", "prior"), ("certified", "certified"), ("paper", "paper"), ("curriculum", "curriculum (uses labels)")]


def main():
    d = load("x4.json")
    cfg = d["config"]
    unit = cfg["B"] * 3.0
    runs = [r for r in d["runs"] if r["staircase"]]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.2), gridspec_kw=dict(width_ratios=[1.15, 1, 1.1]))

    ax = axes[0]
    k = len(runs[0]["hit_stair"]) + 1
    for i, (m, lab) in enumerate(METHODS):
        rs = [r for r in runs if r["method"] == m]
        for r in rs:
            hits = r["hit_stair"] + [r["hit_target"]]
            ys = [h / unit if h is not None else np.nan for h in hits]
            ax.plot(np.arange(1, k + 1) + (i - 1.5) * 0.08, ys, marker="o", ms=3, lw=0.8, color=COLORS[m], alpha=0.8,
                    label=lab if r is rs[0] else None)
    ax.set_xticks(range(1, k + 1))
    ax.set_xticklabels([f"{j}" for j in range(1, k)] + ["target"])
    ax.set_xlabel("parity degree")
    ax.set_ylabel("steps of compute until\naccuracy 0.95")
    ax.set_ylim(0, cfg["steps"])
    ax.set_title("(a) climbing the staircase", loc="left")

    ax = axes[1]
    for m, lab in METHODS:
        rs = [r for r in runs if r["method"] == m]
        c = np.array(rs[0]["compute"]) / unit
        e = np.mean([r["excess"] for r in rs], 0)
        ax.plot(c, e, color=COLORS[m], lw=1.2, label=lab)
    ax.set_xlabel("compute (prior steps)")
    ax.set_ylabel("excess prior risk")
    ax.set_title("(b) the prior risk", loc="left")
    ax.legend(loc="lower left", fontsize=6, handlelength=1.2)

    ax = axes[2]
    cur = [r for r in runs if r["method"] == "curriculum"][0]
    lab = np.array(cur["labels"])
    t = np.array([p[0] for p in cur["values"]])
    V = np.array([p[1] for p in cur["values"]])
    stairs = np.flatnonzero(lab == "stair")
    target = int(np.flatnonzero(lab == "target")[0])
    shades = plt.cm.Blues(np.linspace(0.35, 0.95, len(stairs) + 1))
    for j, s in enumerate(list(stairs) + [target]):
        ax.plot(t, np.maximum(V[:, s], 1e-8), color=shades[j], lw=1.0, label=f"degree {j + 1}" if j < len(stairs) else "target")
    dist = V[:, lab == "distractor"]
    ax.fill_between(t, np.maximum(dist.min(1), 1e-8), dist.max(1), color=MUTED, alpha=0.25, lw=0, label="distractors")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, None)
    ax.set_xlabel("step of the curriculum")
    ax.set_ylabel(r"certificate $\eta\langle\nabla R,\bar g_x\rangle$")
    ax.set_title("(c) values along the curriculum", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6, ncol=3, handlelength=1.0, columnspacing=0.6)
    fig.subplots_adjust(wspace=0.45)
    save(fig, "x4_parity.pdf")


if __name__ == "__main__":
    main()
