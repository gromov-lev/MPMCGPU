"""Generate and store QoI samples of the MLMC levels in single and double precision.

For each level l, parameters theta ~ U[1, 2] are drawn and the QoI is computed on the fine
grid (level l) and, for l > 0, on the coarse grid (level l - 1) with the same parameters, in
both float32 and float64. Additionally, the relative residual ||b - A x|| / ||b|| of each
computed solution x is evaluated in float64 against the float64-assembled system.
Each level is written to ``level{l}.npz`` (see ``SampleConfig`` and ``sample_key``).
"""

import argparse
import secrets
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import cupy as cp
import numpy as np

from mpmcgpu.driver.format import SampleConfig, sample_key, save_npz
from mpmcgpu.evaluator import LevelEvaluator, make_level_evaluator
from mpmcgpu.levels import LevelHierarchy
from mpmcgpu.linalg.systems import tridiagonal_matvec
from mpmcgpu.linalg.types import Matrix, Vector

PRECISIONS = ("float32", "float64")
PARAMETER_RANGE = (1.0, 2.0)
DEFAULT_MAX_ELEMENTS = 2**24


def draw_parameters(seed: int, level: int, chunk: int, size: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(level, chunk)))
    return rng.uniform(*PARAMETER_RANGE, size=size)


def relative_residual(evaluator64: LevelEvaluator, parameters: Vector, x: Matrix) -> Vector:
    """Relative residual of float64 solutions ``x`` w.r.t. the float64-assembled systems."""
    system = evaluator64.assemble(parameters)
    ax = cp.empty_like(system.rhs)
    tridiagonal_matvec(
        lower=system.lower, diagonal=system.diagonal, upper=system.upper, x=x, out=ax
    )
    ax -= system.rhs
    return cp.linalg.norm(ax, axis=-1) / cp.linalg.norm(system.rhs, axis=-1)


def sample_level(
    *,
    hierarchy: LevelHierarchy,
    level: int,
    num_samples: int,
    max_batch: int,
    seed: int,
) -> dict[str, np.ndarray]:
    roles = {"fine": hierarchy.system_size(level)}
    if level > 0:
        roles["coarse"] = hierarchy.system_size(level - 1)

    batch_capacity = min(max_batch, num_samples)
    arrays: dict[str, list[np.ndarray]] = {"theta": []}

    with ExitStack() as stack:
        evaluators = {
            (role, precision): stack.enter_context(
                make_level_evaluator(
                    system_size=size, batch_size=batch_capacity, precision=precision
                )
            )
            for role, size in roles.items()
            for precision in PRECISIONS
        }

        for chunk, start in enumerate(range(0, num_samples, batch_capacity)):
            size = min(batch_capacity, num_samples - start)
            theta_host = draw_parameters(seed, level, chunk, size)
            theta = cp.asarray(theta_host)
            arrays["theta"].append(theta_host)

            for role in roles:
                solutions = {}
                for precision in PRECISIONS:
                    evaluator = evaluators[(role, precision)]
                    solution = evaluator.solve(theta)
                    qoi = evaluator.reduction.reduce(solution, out=cp.empty(size, dtype=np.float64))
                    arrays.setdefault(sample_key("qoi", role, precision), []).append(
                        cp.asnumpy(qoi)
                    )
                    # Copy, since the solution aliases the evaluator storage.
                    solutions[precision] = solution.astype(np.float64, copy=True)

                # The float64 storage is reassembled here, after all solves for this role.
                evaluator64 = evaluators[(role, "float64")]
                for precision, x in solutions.items():
                    residual = relative_residual(evaluator64, theta, x)
                    arrays.setdefault(sample_key("residual", role, precision), []).append(
                        cp.asnumpy(residual)
                    )

    return {name: np.concatenate(chunks) for name, chunks in arrays.items()}


def get_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base-subintervals",
        type=int,
        required=True,
        help="number of grid subintervals on level 0 (system size = subintervals - 1)",
    )
    parser.add_argument(
        "--levels", type=int, required=True, help="finest level L (levels 0, ..., L)"
    )
    parser.add_argument(
        "--samples",
        type=int,
        nargs="+",
        required=True,
        help="number of samples per level (one value for all levels, or L + 1 values)",
    )
    parser.add_argument(
        "--max-batch",
        type=int,
        default=None,
        help=f"maximum systems per batch (default: {DEFAULT_MAX_ELEMENTS} // fine system size)",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="master seed (random if omitted, recorded)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="output directory (default: experiments/results/samples/<timestamp>)",
    )
    return parser.parse_args()


def main() -> None:
    args = get_cli_args()

    num_levels = args.levels + 1
    samples = args.samples
    if len(samples) == 1:
        samples = samples * num_levels
    if len(samples) != num_levels:
        raise ValueError(f"Expected 1 or {num_levels} sample counts, got {len(samples)}")
    if min(samples) < 2:
        raise ValueError("Each level needs at least two samples")

    seed = secrets.randbits(63) if args.seed is None else args.seed
    hierarchy = LevelHierarchy(base_subintervals=args.base_subintervals)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = Path("experiments/results/samples") / timestamp
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Seed: {seed}")
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")

    for level, num_samples in enumerate(samples):
        file = output_dir / f"level{level}.npz"
        if file.exists():
            raise FileExistsError(f"Refusing to overwrite {file}")

        system_size = hierarchy.system_size(level)
        max_batch = args.max_batch or max(1, DEFAULT_MAX_ELEMENTS // system_size)
        config = SampleConfig(
            level=level,
            base_subintervals=hierarchy.base_subintervals,
            refinement=hierarchy.refinement,
            system_size_fine=system_size,
            system_size_coarse=hierarchy.system_size(level - 1) if level > 0 else 0,
            num_samples=num_samples,
            max_batch=max_batch,
            seed=seed,
            device=device,
        )
        print(f"Level {level}: n = {system_size}, N = {num_samples}")
        arrays = sample_level(
            hierarchy=hierarchy,
            level=level,
            num_samples=num_samples,
            max_batch=max_batch,
            seed=seed,
        )
        save_npz(file, config, **arrays)


if __name__ == "__main__":
    main()
