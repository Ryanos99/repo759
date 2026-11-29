#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#include "matmul.cuh"

int main(int argc, char *argv[]) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s n threads_per_block\n", argv[0]);
    return 1;
  }
  const size_t n = std::strtoull(argv[1], nullptr, 10);
  const unsigned int threads_per_block = std::strtoul(argv[2], nullptr, 10);
  if (n == 0 || threads_per_block == 0) {
    std::fprintf(stderr, "n and threads_per_block must be positive integers\n");
    return 1;
  }

  const size_t total = n * n;
  const size_t bytes = total * sizeof(float);

  std::random_device rd;
  std::mt19937 generator(rd());
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> hA(total), hB(total), hC(total);
  for (size_t i = 0; i < total; ++i) {
    hA[i] = dist(generator);
    hB[i] = dist(generator);
  }

  float *dA = nullptr, *dB = nullptr, *dC = nullptr;
  cudaMalloc((void **)&dA, bytes);
  cudaMalloc((void **)&dB, bytes);
  cudaMalloc((void **)&dC, bytes);
  cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  matmul(dA, dB, dC, n, threads_per_block);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost);

  std::printf("%f\n%f\n", hC[total - 1], ms);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  return 0;
}
