#include "matmul.cuh"

template <typename T>
__global__ void matmul_kernel(const T *A, const T *B, T *C, unsigned int n) {
  extern __shared__ unsigned char smem[];
  const unsigned int bd = blockDim.x;
  T *As = reinterpret_cast<T *>(smem);
  T *Bs = As + bd * bd;

  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;
  const unsigned int row = blockIdx.y * bd + ty;
  const unsigned int col = blockIdx.x * bd + tx;

  T sum = 0;
  const unsigned int num_tiles = (n + bd - 1) / bd;
  for (unsigned int t = 0; t < num_tiles; ++t) {
    const unsigned int a_col = t * bd + tx;
    const unsigned int b_row = t * bd + ty;

    As[ty * bd + tx] = (row < n && a_col < n)
                           ? A[static_cast<size_t>(row) * n + a_col]
                           : static_cast<T>(0);
    Bs[ty * bd + tx] = (b_row < n && col < n)
                           ? B[static_cast<size_t>(b_row) * n + col]
                           : static_cast<T>(0);
    __syncthreads();

    for (unsigned int k = 0; k < bd; ++k) {
      sum += As[ty * bd + k] * Bs[k * bd + tx];
    }
    __syncthreads();
  }

  if (row < n && col < n) {
    C[static_cast<size_t>(row) * n + col] = sum;
  }
}

template <typename T>
static void matmul_impl(const T *A, const T *B, T *C, unsigned int n,
                        unsigned int block_dim) {
  const dim3 block(block_dim, block_dim);
  const unsigned int grid_dim = (n + block_dim - 1) / block_dim;
  const dim3 grid(grid_dim, grid_dim);
  const size_t shared_bytes = 2 * block_dim * block_dim * sizeof(T);

  matmul_kernel<T><<<grid, block, shared_bytes>>>(A, B, C, n);
  cudaDeviceSynchronize();
}

__host__ void matmul_1(const int *A, const int *B, int *C, unsigned int n,
                       unsigned int block_dim) {
  matmul_impl(A, B, C, n, block_dim);
}

__host__ void matmul_2(const float *A, const float *B, float *C, unsigned int n,
                       unsigned int block_dim) {
  matmul_impl(A, B, C, n, block_dim);
}

__host__ void matmul_3(const double *A, const double *B, double *C,
                       unsigned int n, unsigned int block_dim) {
  matmul_impl(A, B, C, n, block_dim);
}
