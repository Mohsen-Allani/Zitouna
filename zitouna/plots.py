"""Figure style shared by the notebooks."""
import matplotlib.pyplot as plt
import numpy as np

from .config import FIGURES, LABELS

INK, MUTED, GRID = "#222222", "#6b6b6b", "#e8e8e4"
ACCENT, SECOND, THIRD = "#3a5a40", "#bc6c25", "#457b9d"


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b8b8b2",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": INK, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")


def ranges(ax, rows, colors=None, fmt="{:.1f}"):
    """Dot and 95% interval per row: (name, value, low, high) in percent."""
    for i, (name, v, lo, hi) in enumerate(rows):
        c = colors[i] if colors else ACCENT
        ax.plot([lo, hi], [i, i], color=c, lw=3, alpha=0.35, solid_capstyle="round")
        ax.plot(v, i, "o", color=c, ms=8)
        ax.annotate(fmt.format(v), (v, i), (0, 9), textcoords="offset points",
                    ha="center", color=INK, fontweight="bold", fontsize=10)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.7)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)


def matrix(ax, cm, title=None):
    """Confusion matrix: colour is recall, text gives the count and the recall."""
    r = cm / cm.sum(1, keepdims=True)
    ax.imshow(r, cmap="Greens", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{r[i, j]:.0%}", ha="center", va="center",
                    color="white" if r[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    if title:
        ax.set_title(title)


def tiles(images, titles=None, columns=6, width=2.0, colors=None):
    """Grid of photos."""
    rows = int(np.ceil(len(images) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * width, rows * (width * 0.75 + 0.28)),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, im) in enumerate(zip(axes.flat, images)):
        ax.imshow(im)
        if titles is not None:
            ax.set_title(titles[i], fontsize=8.5, loc="center", fontweight="normal",
                         color=colors[i] if colors else INK, pad=3)
    fig.tight_layout(pad=0.4)
    return fig, axes
