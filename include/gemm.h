#ifndef GEMM_H
#define GEMM_H

#include <cuda_runtime.h>

// 编译时常量（核函数中使用）
constexpr int BLOCK_SIZE = 256;
constexpr int Bm = 128;
constexpr int Bk = 8;
constexpr int Bn = 128;
constexpr int BLOCK_A_ROWS = 32;
constexpr int BLOCK_A_COLS = BLOCK_SIZE / BLOCK_A_ROWS;
constexpr int BLOCK_B_ROWS = 8;
constexpr int BLOCK_B_COLS = BLOCK_SIZE / BLOCK_B_ROWS;
constexpr int BLOCK_C_ROWS = 16;
constexpr int BLOCK_C_COLS = BLOCK_SIZE / BLOCK_C_ROWS;
constexpr int Tm = Bm / BLOCK_C_ROWS;
constexpr int Tn = Bn / BLOCK_C_COLS;

// 核函数声明
__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, 
                                              int M, int K, int N);

// 辅助启动函数（自动计算网格和块大小）
void launch_matrix_multiplication(const float* d_A, const float* d_B, float* d_C,
                                  int M, int K, int N, cudaStream_t stream = 0);

#endif // GEMM_H