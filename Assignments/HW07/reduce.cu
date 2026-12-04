#include <utility>

#include "reduce.cuh"

__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n) {
  extern __shared__ float sdata[];

  const unsigned int tid = threadIdx.x;
  const unsigned int i = blockIdx.x * (blockDim.x * 2) + tid;

  float sum = 0.0f;
  if (i < n) {
    sum = g_idata[i];
  }
  if (i + blockDim.x < n) {
    sum += g_idata[i + blockDim.x];
  }
  sdata[tid] = sum;
  __syncthreads();

  for (unsigned int s = blockDim.x; s > 1;) {
    const unsigned int half = (s + 1) / 2;
    if (tid + half < s) {
      sdata[tid] += sdata[tid + half];
    }
    __syncthreads();
    s = half;
  }

  if (tid == 0) {
    g_odata[blockIdx.x] = sdata[0];
  }
}

__host__ void reduce(float **input, float **output, unsigned int N,
                     unsigned int threads_per_block) {
  const size_t shared_bytes = threads_per_block * sizeof(float);
  unsigned int n = N;

  while (n > 1) {
    const unsigned int elems_per_block = 2 * threads_per_block;
    const unsigned int num_blocks = (n + elems_per_block - 1) / elems_per_block;
    reduce_kernel<<<num_blocks, threads_per_block, shared_bytes>>>(*input,
                                                                   *output, n);
    std::swap(*input, *output);
    n = num_blocks;
  }
  cudaDeviceSynchronize();
}
