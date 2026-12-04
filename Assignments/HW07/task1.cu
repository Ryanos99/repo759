#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "matmul.cuh"

template <typename T, typename MatmulFn>
static void run_test(const std::vector<int> &srcA, const std::vector<int> &srcB,
                     unsigned int n, unsigned int block_dim, MatmulFn matmul) {
  const size_t total = static_cast<size_t>(n) * n;
  const size_t bytes = total * sizeof(T);

  std::vector<T> hA(srcA.begin(), srcA.end());
  std::vector<T> hB(srcB.begin(), srcB.end());
  std::vector<T> hC(total, static_cast<T>(0));

  T *dA = nullptr, *dB = nullptr, *dC = nullptr;
  cudaMalloc((void **)&dA, bytes);
  cudaMalloc((void **)&dB, bytes);
  cudaMalloc((void **)&dC, bytes);
  cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dC, hC.data(), bytes, cudaMemcpyHostToDevice);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  matmul(dA, dB, dC, n, block_dim);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    std::exit(1);
  }

  cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost);

  std::cout << hC[0] << "\n" << hC[total - 1] << "\n" << ms << "\n";

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
}

int main(int argc, char *argv[]) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s n block_dim\n", argv[0]);
    return 1;
  }
  const unsigned int n = std::strtoul(argv[1], nullptr, 10);
  const unsigned int block_dim = std::strtoul(argv[2], nullptr, 10);
  if (n == 0 || block_dim == 0) {
    std::fprintf(stderr, "n and block_dim must be positive integers\n");
    return 1;
  }
  if (block_dim > 32) {
    std::fprintf(stderr, "block_dim must be <= 32 (max 1024 threads/block)\n");
    return 1;
  }

  const size_t total = static_cast<size_t>(n) * n;
  std::mt19937 generator(759);
  std::uniform_int_distribution<int> dist(-10, 10);
  std::vector<int> srcA(total), srcB(total);
  for (size_t i = 0; i < total; ++i) {
    srcA[i] = dist(generator);
    srcB[i] = dist(generator);
  }

  std::cout << std::fixed << std::setprecision(2);
  run_test<int>(srcA, srcB, n, block_dim, matmul_1);
  run_test<float>(srcA, srcB, n, block_dim, matmul_2);
  run_test<double>(srcA, srcB, n, block_dim, matmul_3);
  return 0;
}
