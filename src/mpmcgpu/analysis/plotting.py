"""Plot helpers shared by the analysis notebooks."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

FIGURE_DIR = Path(__file__).resolve().parents[3] / "experiments" / "figures"

PRECISION_STYLE: dict[str, dict[str, Any]] = {
    "float32": {"color": "tab:orange", "marker": "s", "label": "FP32"},
    "float64": {"color": "tab:blue", "marker": "o", "label": "FP64"},
}


def save_pdf(fig: Figure, name: str, directory: Path = FIGURE_DIR) -> Path:
    """Save ``fig`` as ``<directory>/<name>.pdf`` and return the path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.pdf"
    fig.savefig(path)
    return path


def add_reference_slope(
    ax, x: np.ndarray, order: float, anchor: float, label: str | None = None, **kwargs
) -> None:
    """Draw ``anchor * (x / x[0])**order`` on a log-log axis."""
    x = np.asarray(x, dtype=float)
    ax.plot(x, anchor * (x / x[0]) ** order, "k--", lw=1, label=label, **kwargs)


def format_power_two(x) -> str:
    if not isinstance(x, (int, np.integer)) or x <= 0 or x & (x - 1) != 0:
        raise ValueError(f"{x} is not a power of two")

    return rf"$2^{{{int(x).bit_length() - 1}}}$"


def add_heatmap_text(ax, heatmap: pd.DataFrame) -> None:
    for i in range(len(heatmap.index)):
        for j in range(len(heatmap.columns)):
            ax.text(
                j,
                i,
                f"{heatmap.iloc[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=9,
            )


def plot_heatmap(
    fig,
    ax,
    heatmap: pd.DataFrame,
    title: str,
    color: str = "Blues",
    bar: dict[str, Any] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    annotate: bool = False,
    ylabel: str = "System dimension",
    ytick_format: Callable[[Any], str] = format_power_two,
) -> None:
    # Missing values
    ax.set_facecolor("lightgray")

    norm = None
    tick_labels = None
    if vmin is not None and vmax is not None:
        max_factor = max(vmax, 1 / vmin)
        max_pow2: int = np.ceil(np.log2(max_factor))

        norm = LogNorm(vmin=1 / 2**max_pow2, vmax=2**max_pow2)

        tick_exponents = np.arange(-max_pow2, max_pow2 + 1)
        ticks = 2.0**tick_exponents
        tick_labels = [
            rf"$\frac{{1}}{{{2 ** int(-e)}}}\times$" if e < 0 else rf"${2 ** int(e)}\times$"
            for e in tick_exponents
        ]

    sns.heatmap(
        heatmap, ax=ax, cmap=color, norm=norm, linewidths=0.5, linecolor="white", cbar_kws=bar
    )

    ax.set_title(title)
    ax.set_xlabel("Number of systems")
    ax.set_ylabel(ylabel)

    ax.set_xticks(
        np.arange(len(heatmap.columns)) + 0.5,
        labels=[format_power_two(x) for x in heatmap.columns],
    )
    ax.set_yticks(
        np.arange(len(heatmap.index)) + 0.5,
        labels=[ytick_format(y) for y in heatmap.index],
    )

    cbar = ax.collections[0].colorbar
    cbar.minorticks_off()
    if tick_labels is not None:
        cbar.set_ticks(ticks, labels=tick_labels)

    for value in (heatmap.min().min(), heatmap.max().max()):
        cbar.ax.axhline(
            value,
            color="black",
            linewidth=2,
        )
        cbar.ax.annotate(
            f"{value:.2f}×",
            xy=(0.5, value),
            xycoords=("axes fraction", "data"),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="black",
        )

    if annotate:
        add_heatmap_text(ax, heatmap)


def plot_grid(
    df: pd.DataFrame,
    ncols: int,
    x: str,
    y: str,
    values: list[tuple[str, ...]],
    title: str,
    color: str = "Blues",
    bar: dict[str, Any] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    ylabel: str = "System dimension",
    ytick_format: Callable[[Any], str] = format_power_two,
) -> Figure:
    nrows = 1 + len(values) // (ncols - 1)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(7 * ncols, 4 * nrows), layout="constrained", squeeze=False
    )
    fig.suptitle(title)

    for ax, z in zip(axes.flat, values, strict=False):
        heatmap = df[z].unstack(x)
        plot_heatmap(
            fig=fig,
            ax=ax,
            heatmap=heatmap,
            title=z[0],
            color=color,
            bar=bar,
            vmin=vmin,
            vmax=vmax,
            ylabel=ylabel,
            ytick_format=ytick_format,
        )

    # Hide unused subplots
    for ax in list(axes.flat)[len(values) :]:
        ax.set_visible(False)

    return fig
