"""Thesis figure formatting, matching the article/11pt/a4paper/lmodern setup of thesis/thesis.tex.

Text is rendered by LaTeX with the thesis macros (``thesis/config/macros.tex``).
"""

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

THESIS_DIR = Path(__file__).resolve().parents[3] / "thesis"
THESIS_FIGURE_DIR = THESIS_DIR / "figures"
THESIS_MACROS = THESIS_DIR / "config" / "macros.tex"

# \the\textwidth for article, 11pt, a4paper without geometry (size11.clo caps it at 360pt).
TEXTWIDTH_PT = 360.0
TEXTWIDTH_IN = TEXTWIDTH_PT / 72.27

# LaTeX font sizes at 11pt base size.
NORMALSIZE = 10.95
SMALL = 10.0
FOOTNOTESIZE = 9.0

LATEX_PREAMBLE = "\n".join(
    [
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{amsmath,amssymb,mathtools,bm}",
        rf"\input{{{THESIS_MACROS.as_posix()}}}",
    ]
)

THESIS_RC: dict[str, Any] = {
    "text.usetex": True,
    "text.latex.preamble": LATEX_PREAMBLE,
    "font.family": "serif",
    "font.size": SMALL,
    "axes.labelsize": SMALL,
    "axes.titlesize": SMALL,
    "figure.titlesize": SMALL,
    "xtick.labelsize": FOOTNOTESIZE,
    "ytick.labelsize": FOOTNOTESIZE,
    "legend.fontsize": FOOTNOTESIZE,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.0,
    "lines.markersize": 4.0,
    "axes.linewidth": 0.6,
    "figure.constrained_layout.use": True,
    # "standard" keeps the PDF at exactly the requested size; "tight" would change the width.
    "savefig.bbox": "standard",
    "savefig.format": "pdf",
}


def figsize(width: float = 1.0, aspect: float = 0.4) -> tuple[float, float]:
    """Figure size in inches for ``width`` × textwidth and height = ``aspect`` × figure width."""
    w = width * TEXTWIDTH_IN
    return (w, aspect * w)


def thesis_style() -> AbstractContextManager:
    """Context manager applying the thesis rcParams; notebook defaults are restored on exit."""
    return plt.rc_context(THESIS_RC)


def save_thesis_figure(fig: Figure, name: str, directory: Path = THESIS_FIGURE_DIR) -> Path:
    """Save ``fig`` as ``<directory>/<name>.pdf`` and return the path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.pdf"
    fig.savefig(path, bbox_inches=None)
    return path
