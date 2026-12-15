import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

POS_COLOR = "#2a78d6"
NEG_COLOR = "#e0457b"
INK = "#0b0b0b"
GRID = "#e4e3df"
THRESHOLD_COLORS = {"40%": "#8e5bd0", "50%": "#2f9e5b", "60%": "#2a78d6"}


def apply_style(base=12):
    plt.rcParams.update({
        "font.size": base, "axes.titlesize": base + 1, "axes.labelsize": base,
        "xtick.labelsize": base - 1, "ytick.labelsize": base - 1, "legend.fontsize": base - 1,
        "axes.edgecolor": INK, "axes.linewidth": 1.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def class_handles(name1, name0, n1=None, n0=None):
    label1 = f"{name1} (n = {n1})" if n1 is not None else name1
    label0 = f"{name0} (n = {n0})" if n0 is not None else name0
    return [Patch(facecolor=POS_COLOR, edgecolor=INK, alpha=0.6, label=label1),
            Patch(facecolor=NEG_COLOR, edgecolor=INK, alpha=0.6, label=label0)]


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
