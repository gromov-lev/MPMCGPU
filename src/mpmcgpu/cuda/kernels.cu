#include <cuda_runtime.h>

template <typename T, typename Model>
__global__
void parametric_poisson_1d(const double* samples, int batch_size, int system_size,
                           double left_boundary, double mesh_width, T* lower, T* diagonal, T* upper,
                           T* rhs) {
    const long long num_entries = static_cast<long long>(batch_size) * system_size;

    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_entries)
        return;

    const int idx_sample = static_cast<int>(i / system_size);
    const int idx_row = static_cast<int>(i - static_cast<long long>(idx_sample) * system_size);

    const double parameter = samples[idx_sample];

    const double x_left = left_boundary + (idx_row + 0.5) * mesh_width;
    const double x_middle = left_boundary + (idx_row + 1.0) * mesh_width;
    const double x_right = left_boundary + (idx_row + 1.5) * mesh_width;

    const double k_left = Model::coefficient(x_left, parameter);
    const double k_right = Model::coefficient(x_right, parameter);

    diagonal[i] = k_left + k_right;
    lower[i] = (idx_row == 0) ? 0.0 : -k_left;
    upper[i] = (idx_row == system_size - 1) ? 0.0 : -k_right;

    rhs[i] = (mesh_width * mesh_width) * Model::source(x_middle, parameter);
}

struct QuadraticPoisson {
    static __device__ __forceinline__
    double coefficient(double x, double theta) {
        return 1.0 + theta * x * x;
    }

    static __device__ __forceinline__
    double source(double x, double theta) {
        return theta * (1.0 + 3.0 * theta * x * x);
    }
};