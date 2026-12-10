"""Figure style of the paper, and drawing in the simplex of three tokens."""
import matplotlib.pyplot as plt
import numpy as np

from data import FIGURES

USETEX = True   # text typeset by LaTeX, Times for the text and Computer Modern for the math; set to False without LaTeX

AXES = {"axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "axes.spines.top": False, "axes.spines.right": False}   # for the figures with axes


def style(size=8, **rc):
    plt.rcParams.update({"text.usetex": USETEX, "text.latex.preamble": r"\usepackage{times}\usepackage{amsmath,amssymb}",
                         "font.family": "serif", "font.size": size, "figure.dpi": 150, **rc})


def save(fig, name, dpi=300):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=dpi)


# ---------------------------------------------------------------- the simplex of three tokens A, B, C

VERTICES = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
MARK = {0: ("o", "tab:blue"), 1: ("X", "tab:orange"), 2: ("s", "tab:red")}   # marker and colour of an equilibrium, by its number u of unstable directions


def xy(s):
    """Point of the drawn triangle with corners A, B, C for an occupation s, or vector of the triangle for a direction z of the simplex (1^T z = 0)."""
    return np.asarray(s) @ VERTICES


def triangle(ax, label_at, **text):
    """The triangle and the names of its corners, placed at the three points `label_at`."""
    ax.plot(*np.vstack([VERTICES, VERTICES[0]]).T, color="k", lw=0.8)
    for name, position in zip("ABC", label_at):
        ax.text(*position, name, ha="center", va="center", **text)
    ax.set_aspect("equal")
    ax.axis("off")


def arrows(ax, points, field, length, **quiver):
    """Arrows of the same length along the vector field at the points: they show vector field direction, not its length.

    No arrow is drawn at an equilibrium, where the field is zero and has no direction.
    """
    d = xy(field)
    d = length * d / np.linalg.norm(d, axis=1, keepdims=True)
    ax.quiver(*xy(points).T, *d.T, angles="xy", scale_units="xy", scale=1, **quiver)


def mark(ax, u, s, size, marks=MARK):
    """Mark of an equilibrium s with u unstable directions."""
    ax.scatter(*xy(s), marker=marks[u][0], color=marks[u][1], s=size, edgecolor="k", linewidth=0.4, zorder=5 + u, clip_on=False)


def mark_handles(names, size, marks=MARK):
    """Legend keys of the three types of equilibria."""
    return [plt.Line2D([], [], linestyle="", marker=marks[u][0], color=marks[u][1], markeredgecolor="k", markeredgewidth=0.4,
                       markersize=size, label=names[u]) for u in marks]
