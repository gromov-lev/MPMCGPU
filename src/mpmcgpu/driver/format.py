"""Result file formats (flat ``.npz`` files of config fields and data arrays)."""

from dataclasses import dataclass, fields, is_dataclass
from enum import StrEnum, auto
from pathlib import Path
from typing import Any

import numpy as np

from mpmcgpu.linalg.types import Vector


@dataclass(frozen=True, kw_only=True)
class BenchmarkMetadata:
    """Run metadata (constant within a sweep)."""

    time_unit: str
    device: str
    seed: int
    warmup: int
    repetitions: int

    class Columns(StrEnum):
        time_unit = auto()
        device = auto()
        seed = auto()
        warmup = auto()
        repetitions = auto()


@dataclass(frozen=True, kw_only=True)
class BenchmarkConfig:
    system_size: int
    batch_size: int
    precision: str

    class Columns(StrEnum):
        system_size = auto()
        batch_size = auto()
        precision = auto()


@dataclass(frozen=True, kw_only=True)
class BenchmarkTimings:
    assembly: Vector
    solution: Vector
    reduction: Vector

    class Columns(StrEnum):
        assembly = auto()
        solution = auto()
        reduction = auto()

    class Derived(StrEnum):
        total = auto()


@dataclass(frozen=True, kw_only=True)
class BenchmarkResult:
    metadata: BenchmarkMetadata
    config: BenchmarkConfig
    timings: BenchmarkTimings


@dataclass(frozen=True, kw_only=True)
class SampleConfig:
    """Configuration of the samples of one MLMC level.

    ``system_size_coarse`` is 0 on level 0, where no coarse samples exist. Parameters of chunk
    ``b`` are drawn from ``SeedSequence(seed, spawn_key=(level, b))``, so reproducing the samples
    also requires the same ``max_batch``.
    """

    level: int
    base_subintervals: int
    refinement: int
    system_size_fine: int
    system_size_coarse: int
    num_samples: int
    max_batch: int
    seed: int
    device: str


def sample_key(quantity: str, role: str, precision: str) -> str:
    """Array name in a sample file, e.g. ``qoi_fine_float32`` or ``residual_coarse_float64``."""
    return f"{quantity}_{role}_{precision}"


class Stats(StrEnum):
    mean = auto()
    median = auto()
    std = auto()
    min = auto()
    max = auto()
    sum = auto()
    cv = auto()


def save_npz(file: Path, *objects: object, **arrays: np.ndarray) -> None:
    """Save the fields of dataclass instances and additional arrays to a flat ``.npz`` file."""
    data: dict[str, Any] = {}

    def add(name: str, value: Any) -> None:
        if name in data:
            raise ValueError(f"Duplicate field: {name}")
        data[name] = value

    for obj in objects:
        if not is_dataclass(obj) or isinstance(obj, type):
            raise TypeError("Expected dataclass instances")
        for field in fields(obj):
            value = getattr(obj, field.name)
            if is_dataclass(value) and not isinstance(value, type):
                raise TypeError(f"Nested dataclass field ({field.name}) not supported")
            add(field.name, value)

    for name, value in arrays.items():
        add(name, value)

    np.savez_compressed(file=file, allow_pickle=False, **data)
