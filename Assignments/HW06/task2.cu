#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#include "stencil.cuh"

int main(int argc, char *argv[]) {
  if (argc < 4) {
    std::fprintf(stderr, "Usage: %s n R threads_per_block\n", argv[0]);
    return 1;
  }
  const unsigned int n = std::strtoul(argv[1], nullptr, 10);
  const unsigned int R = std::strtoul(argv[2], nullptr, 10);
  const unsigned int threads_per_block = std::strtoul(argv[3], nullptr, 10);
  if (n == 0 || R == 0 || threads_per_block == 0) {
    std::fprintf(stderr,
                 "n, R and threads_per_block must be positive integers\n");
    return 1;
  }
  if (threads_per_block < 2 * R + 1) {
    std::fprintf(stderr, "threads_per_block must be >= 2 * R + 1\n");
    return 1;
  }

  const unsigned int mask_len = 2 * R + 1;
  const size_t image_bytes = static_cast<size_t>(n) * sizeof(float);
  const size_t mask_bytes = static_cast<size_t>(mask_len) * sizeof(float);

  std::random_device rd;
  std::mt19937 generator(rd());
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_image(n), h_output(n), h_mask(mask_len);
  for (unsigned int i = 0; i < n; ++i) {
    h_image[i] = dist(generator);
  }
  for (unsigned int i = 0; i < mask_len; ++i) {
    h_mask[i] = dist(generator);
  }

  float *d_image = nullptr, *d_mask = nullptr, *d_output = nullptr;
  cudaMalloc((void **)&d_image, image_bytes);
  cudaMalloc((void **)&d_mask, mask_bytes);
  cudaMalloc((void **)&d_output, image_bytes);
  cudaMemcpy(d_image, h_image.data(), image_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_mask, h_mask.data(), mask_bytes, cudaMemcpyHostToDevice);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  stencil(d_image, d_mask, d_output, n, R, threads_per_block);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  cudaMemcpy(h_output.data(), d_output, image_bytes, cudaMemcpyDeviceToHost);

  std::printf("%f\n%f\n", h_output[n - 1], ms);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_image);
  cudaFree(d_mask);
  cudaFree(d_output);
  return 0;
}
