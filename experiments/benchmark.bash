#!/usr/bin/env bash
set -euo pipefail

# System sizes follow the MLMC level hierarchy of samples.bash:
# level l has base_subintervals * 2^l - 1 = 2^(l+2) - 1 unknowns (3, 7, ..., 4095).
base_subintervals=4
levels=10  # finest level L (levels 0, ..., L)

# Upper bound on system_size * batch_size (peak memory about 6 GiB in float64).
max_elements=$((2**26))

precisions=("float32" "float64")

warmup=20
repetitions=100

# Set SEED to reproduce a run; otherwise a random 63-bit seed is drawn.
seed="${SEED:-$(( $(od -An -N8 -tu8 /dev/urandom) & 0x7FFFFFFFFFFFFFFF ))}"

timestamp="$(date +'%Y-%m-%d_%H-%M-%S')"
output_dir="experiments/results/benchmark/$timestamp"

mkdir -p "$output_dir"

cat > "$output_dir/sweep.txt" <<EOF
base_subintervals=$base_subintervals
levels=$levels
max_elements=$max_elements
precisions=${precisions[*]}
warmup=$warmup
repetitions=$repetitions
seed=$seed
EOF

echo "Starting benchmark sweep"
echo "Output directory: $output_dir"
echo "Seed: $seed"

for ((level = 0; level <= levels; level++)); do
    system_size=$((base_subintervals * 2**level - 1))

    for ((batch_size = 1;
          batch_size <= max_elements / system_size;
          batch_size *= 2)); do

        for precision in "${precisions[@]}"; do

            echo "Running: level=$level, system=$system_size, batch=$batch_size, precision=$precision"

            python -m mpmcgpu.driver.benchmark \
                --system-size "$system_size" \
                --batch-size "$batch_size" \
                --precision "$precision" \
                --warmup "$warmup" \
                --repetitions "$repetitions" \
                --seed "$seed" \
                --output-dir "$output_dir"

        done
    done
done

echo "Benchmark sweep completed."
