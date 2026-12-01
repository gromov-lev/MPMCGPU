"""Loading of stored experiment results."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

TIMESTAMP_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}")


def latest_result_dir(root: Path) -> Path:
    """Return the most recent timestamped (YYYY-MM-DD_HH-MM-SS) run directory in ``root``."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Results directory not found: {root}")

    runs = sorted(d for d in root.iterdir() if d.is_dir() and TIMESTAMP_PATTERN.fullmatch(d.name))
    if not runs:
        raise FileNotFoundError(f"No timestamped result directories found in {root}")
    return runs[-1]


def npz_files(result_dir: Path) -> list[Path]:
    files = sorted(Path(result_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files found in {result_dir}")
    return files


def load_npz_frame(file: Path) -> pd.DataFrame:
    """Load a flat ``.npz`` file as a DataFrame (scalar fields are broadcast over the rows)."""
    with np.load(file, allow_pickle=False) as data:
        return pd.DataFrame({key: data[key] for key in data.files}, copy=True)


def load_benchmark_dir(result_dir: Path) -> pd.DataFrame:
    """One row per timed repetition, for all configurations in ``result_dir``."""
    return pd.concat((load_npz_frame(f) for f in npz_files(result_dir)), ignore_index=True)


def load_sample_dir(result_dir: Path) -> pd.DataFrame:
    """One row per sample, for all levels in ``result_dir``.

    Coarse columns are NaN on level 0, where no coarse samples exist.
    """
    frames = [load_npz_frame(f) for f in npz_files(result_dir)]
    return pd.concat(frames, ignore_index=True).sort_values("level", kind="stable")
