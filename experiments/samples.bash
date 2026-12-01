#!/usr/bin/env bash
set -euo pipefail

# Configuration
base_subintervals=4  # level 0: 3 unknowns, level l: 4 * 2^l - 1 unknowns
levels=10            # finest level L (levels 0, ..., L); level 10 has 4095 unknowns
samples=(10000)      # one count for all levels, or L + 1 counts
seed=20261125

timestamp="$(date +'%Y-%m-%d_%H-%M-%S')"
output_dir="experiments/results/samples/$timestamp"

python -m mpmcgpu.driver.samples \
    --base-subintervals "$base_subintervals" \
    --levels "$levels" \
    --samples "${samples[@]}" \
    --seed "$seed" \
    --output-dir "$output_dir"
