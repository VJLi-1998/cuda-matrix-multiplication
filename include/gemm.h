#ifndef GEMM_H
#define GEMM_H

#include <cuda_runtime.h>

#define FLOAT4(value) reinterpret_cast<float4*>(&value)[0]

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

constexpr int LOG2_BLOCK_A_COLS = __builtin_ctz(BLOCK_A_COLS);
constexpr int LOG2_BLOCK_B_COLS = __builtin_ctz(BLOCK_B_COLS);
constexpr int LOG2_BLOCK_C_COLS = __builtin_ctz(BLOCK_C_COLS);

constexpr int Tm = Bm / BLOCK_C_ROWS;
constexpr int Tn = Bn / BLOCK_C_COLS;

constexpr int TOTAL_VERSION = 5;

// 辅助启动函数（自动计算网格和块大小）
void launch_matrix_multiplication(const float* d_A, const float* d_B, float* d_C,
                                  int M, int K, int N, int version, cudaStream_t stream = 0);

#endif // GEMM_H