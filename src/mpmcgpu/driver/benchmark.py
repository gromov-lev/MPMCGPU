"""Time the stages (assembly, solve, reduction) of batched QoI sample computation."""

import argparse
from pathlib import Path

import cupy as cp
import numpy as np

from mpmcgpu.driver.format import (
    BenchmarkConfig,
    BenchmarkMetadata,
    BenchmarkResult,
    BenchmarkTimings,
    save_npz,
)
from mpmcgpu.evaluator import make_level_evaluator
from mpmcgpu.linalg.types import Vector


def benchmark(
    *,
    samples: Vector,
    system_size: int,
    precision: np.dtype,
    seed: int,
    num_warmups: int = 10,
    num_repetitions: int = 50,
) -> BenchmarkResult:
    """Time the stages for the parameter ``samples``, which were drawn with ``seed``."""
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
    metadata = BenchmarkMetadata(
        time_unit="ms",
        device=device,
        seed=seed,
        warmup=num_warmups,
        repetitions=num_repetitions,
    )
    config = BenchmarkConfig(
        system_size=system_size, batch_size=samples.size, precision=str(precision)
    )
    timings = BenchmarkTimings(
        assembly=np.empty(num_repetitions),
        solution=np.empty(num_repetitions),
        reduction=np.empty(num_repetitions),
    )
    events = tuple(cp.cuda.Event() for _ in range(4))
    qoi = cp.empty(samples.size, dtype=np.float64)

    with make_level_evaluator(
        system_size=system_size, batch_size=samples.size, precision=precision
    ) as evaluator:
        for rep in range(-num_warmups, num_repetitions):
            events[0].record()
            batch = evaluator.assembler.assemble(samples, out=evaluator.batch)
            events[1].record()
            solution = evaluator.solver.solve(batch)
            events[2].record()
            evaluator.reduction.reduce(solution, out=qoi)
            events[3].record()

            events[-1].synchronize()

            if rep >= 0:
                timings.assembly[rep] = cp.cuda.get_elapsed_time(events[0], events[1])
                timings.solution[rep] = cp.cuda.get_elapsed_time(events[1], events[2])
                timings.reduction[rep] = cp.cuda.get_elapsed_time(events[2], events[3])

    return BenchmarkResult(metadata=metadata, config=config, timings=timings)


def get_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--system-size", type=int, required=True, help="number of unknowns per system"
    )
    parser.add_argument("--batch-size", type=int, required=True, help="number of systems per batch")
    parser.add_argument(
        "--precision",
        choices=("float32", "float64"),
        required=True,
        help="system and solver precision",
    )
    parser.add_argument("--warmup", type=int, default=20, help="number of warm-up batches")
    parser.add_argument("--repetitions", type=int, default=50, help="number of measurements")
    parser.add_argument("--seed", type=int, default=12345, help="parameter sample seed")
    parser.add_argument("--output-dir", type=str, default=".", help="output directory")
    return parser.parse_args()


def get_filename(system_size: int, batch_size: int, precision: str) -> str:
    return f"n{system_size}_b{batch_size}_{precision}.npz"


def main() -> None:
    args = get_cli_args()
    file = Path(args.output_dir) / get_filename(
        system_size=args.system_size, batch_size=args.batch_size, precision=args.precision
    )

    rng = np.random.default_rng(np.random.SeedSequence(args.seed))
    samples = rng.uniform(1.0, 2.0, size=args.batch_size)

    result = benchmark(
        samples=cp.asarray(samples),
        system_size=args.system_size,
        precision=np.dtype(args.precision),
        seed=args.seed,
        num_warmups=args.warmup,
        num_repetitions=args.repetitions,
    )
    save_npz(file, result.metadata, result.config, result.timings)


if __name__ == "__main__":
    main()
