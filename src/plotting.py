"""Shared plot style so every figure in the project looks the same."""

import matplotlib.pyplot as plt

# warm, earthy palette (brown / orange / olive) used across all figures
PALETTE = ["#8B5A2B", "#D2913C", "#6B7F3A", "#B5563A", "#4E3B31",
           "#C9B27C", "#7A4E6D", "#3F6E66"]
MAIN = PALETTE[0]
ACCENT = PALETTE[1]
CMAP = "YlOrBr"


def setup():
    plt.rcParams.update({
        "figure.figsize": (8, 4.5),
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
        "axes.titleweight": "bold",
        "font.size": 10,
    })


def save(fig, name, folder="../figures"):
    fig.savefig(f"{folder}/{name}.png", bbox_inches="tight", dpi=150)
