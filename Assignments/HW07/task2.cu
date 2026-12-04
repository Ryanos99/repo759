#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#include "reduce.cuh"

int main(int argc, char *argv[]) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s N threads_per_block\n", argv[0]);
    return 1;
  }
  const unsigned int N = std::strtoul(argv[1], nullptr, 10);
  const unsigned int threads_per_block = std::strtoul(argv[2], nullptr, 10);
  if (N == 0 || threads_per_block == 0 || threads_per_block > 1024) {
    std::fprintf(
        stderr, "N must be positive; threads_per_block must be in [1, 1024]\n");
    return 1;
  }

  std::random_device rd;
  std::mt19937 generator(rd());
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> h_input(N);
  for (auto &x : h_input) {
    x = dist(generator);
  }

  const unsigned int elems_per_block = 2 * threads_per_block;
  const unsigned int num_blocks = (N + elems_per_block - 1) / elems_per_block;

  float *d_input = nullptr, *d_output = nullptr;
  cudaMalloc((void **)&d_input, static_cast<size_t>(N) * sizeof(float));
  cudaMalloc((void **)&d_output,
             static_cast<size_t>(num_blocks) * sizeof(float));
  cudaMemcpy(d_input, h_input.data(), static_cast<size_t>(N) * sizeof(float),
             cudaMemcpyHostToDevice);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  reduce(&d_input, &d_output, N, threads_per_block);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    return 1;
  }

  float sum = 0.0f;
  cudaMemcpy(&sum, d_input, sizeof(float), cudaMemcpyDeviceToHost);

  std::printf("%f\n%f\n", sum, ms);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_input);
  cudaFree(d_output);
  return 0;
}
