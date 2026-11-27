import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures" / "pdf"

TEXT_WIDTH = 6.3
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
COLORS = {
    "prior": "#52514e",
    "paper": "#eb6834",
    "certified": "#2a78d6",
    "ledger": "#1baf7a",
    "heuristic": "#6250d6",
    "test": "#e87ba4",
    "lookahead": "#eda100",
    "curriculum": "#eda100",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def load(name):
    return json.load(open(RESULTS / name))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)
