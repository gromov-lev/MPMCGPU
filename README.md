# MPMCGPU

Mixed-precision multilevel Monte Carlo for GPUs

## Experiments

### Setup

Software dependencies of the project are managed by [pixi](https://pixi.prefix.dev/latest/). You can install pixi via the installation script

```bash
curl -fsSL https://pixi.sh/install.sh | PIXI_NO_TELEMETRY=1 bash
```

or by downloading the binary directly from the [pixi github](https://github.com/prefix-dev/pixi/releases).

To install the runtime dependencies (around 3GB since this includes CUDA libraries)

```bash
pixi install --locked
```

### Running

All commands are run from the repository root.

```bash
# QoI samples for MLMC levels 0..L (fine + coarse grid, float32 + float64, residuals)
pixi run python -m mpmcgpu.driver.samples --base-subintervals 4 --levels 4 --samples 2000 --seed 1
pixi run bash experiments/samples.bash      # configured sample run

# GPU timings of the stages (assembly, solve, reduction) for one configuration
pixi run python -m mpmcgpu.driver.benchmark --system-size 1024 --batch-size 1024 --precision float32
pixi run bash experiments/benchmark.bash    # sweep over system and batch sizes

# Tests
pixi run -e dev pytest -q
```

### Results

Raw results are stored as flat `.npz` files (config fields + data arrays) in timestamped directories:

- `experiments/results/<timestamp>/n{n}_b{b}_{precision}.npz`: benchmark timings in ms per batch
  for each repetition (`assembly`, `solution`, `reduction`).
- `experiments/results/samples/<timestamp>/level{l}.npz`: parameters `theta`,
  `qoi_{fine,coarse}_{float32,float64}` and `residual_{fine,coarse}_{float32,float64}` together with the
  level configuration and seed.

Post-processing is done offline in `experiments/benchmark.ipynb` (timings, FP32/FP64 speedup) and
`experiments/mlmc.ipynb` (convergence, correction variances, residuals and MLMC sample allocation).
Figures are written to `experiments/figures/`.

## Code structure

- `mpmcgpu.linalg`: batched tridiagonal systems, finite difference assembly (CUDA kernel in
  `mpmcgpu/cuda/kernels.cu`), cuSPARSE batched tridiagonal solver and the QoI reduction.
- `mpmcgpu.evaluator`: `LevelEvaluator`, which combines these components into QoI evaluation for one
  system size and precision. `mpmcgpu.levels` defines the level hierarchy.
- `mpmcgpu.driver`: command line drivers and result file formats.
- `mpmcgpu.analysis`: loading and plotting helpers for the notebooks.
