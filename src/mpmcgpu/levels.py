"""Discretization levels of the MLMC hierarchy."""

from dataclasses import dataclass

from mpmcgpu.evaluator import DOMAIN


@dataclass(frozen=True, kw_only=True)
class LevelHierarchy:
    """Uniform grids with ``base_subintervals * refinement**level`` subintervals."""

    base_subintervals: int
    refinement: int = 2
    domain: tuple[float, float] = DOMAIN

    def __post_init__(self) -> None:
        if self.base_subintervals < 2:
            raise ValueError("Need at least two subintervals (one unknown) on level 0")
        if self.refinement < 2:
            raise ValueError("Refinement factor must be at least two")

    def num_subintervals(self, level: int) -> int:
        if level < 0:
            raise ValueError(f"Level ({level}) must be non-negative")
        return self.base_subintervals * self.refinement**level

    def system_size(self, level: int) -> int:
        """Number of interior grid points, i.e. unknowns of the linear system."""
        return self.num_subintervals(level) - 1

    def mesh_width(self, level: int) -> float:
        return (self.domain[1] - self.domain[0]) / self.num_subintervals(level)
