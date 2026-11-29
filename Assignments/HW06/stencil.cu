#include "stencil.cuh"

__global__ void stencil_kernel(const float *image, const float *mask,
                               float *output, unsigned int n, unsigned int R) {
  extern __shared__ float shmem[];
  const unsigned int mask_len = 2 * R + 1;
  const unsigned int tile_len = blockDim.x + 2 * R;
  float *s_mask = shmem;
  float *s_image = s_mask + mask_len;
  float *s_out = s_image + tile_len;

  const unsigned int tid = threadIdx.x;
  const long long block_start = static_cast<long long>(blockIdx.x) * blockDim.x;
  const long long gi = block_start + tid;

  for (unsigned int j = tid; j < mask_len; j += blockDim.x) {
    s_mask[j] = mask[j];
  }

  for (unsigned int j = tid; j < tile_len; j += blockDim.x) {
    const long long src = block_start - static_cast<long long>(R) + j;
    s_image[j] = (src >= 0 && src < n) ? image[src] : 1.0f;
  }
  __syncthreads();

  if (gi < n) {
    float sum = 0.0f;
    for (unsigned int k = 0; k < mask_len; ++k) {
      sum += s_image[tid + k] * s_mask[k];
    }
    s_out[tid] = sum;
    output[gi] = s_out[tid];
  }
}

__host__ void stencil(const float *image, const float *mask, float *output,
                      unsigned int n, unsigned int R,
                      unsigned int threads_per_block) {
  const unsigned int num_blocks =
      (n + threads_per_block - 1) / threads_per_block;
  const size_t shmem_bytes =
      ((2 * R + 1) + (threads_per_block + 2 * R) + threads_per_block) *
      sizeof(float);
  stencil_kernel<<<num_blocks, threads_per_block, shmem_bytes>>>(image, mask,
                                                                 output, n, R);
  cudaDeviceSynchronize();
}
