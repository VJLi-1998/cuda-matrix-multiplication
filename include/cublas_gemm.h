#ifndef CUBLAS_GEMM_H
#define CUBLAS_GEMM_H

#include <cublas_v2.h>

// 行主序的 C = A * B  (A: MxK, B: KxN, C: MxN)
// 内部自动处理 cuBLAS 的列主序约定
void cublas_sgemm_row_major(cublasHandle_t handle,
                             int M, int K, int N,
                             const float* d_A, const float* d_B, float* d_C,
                             float alpha = 1.0f, float beta = 0.0f);

#endif // CUBLAS_GEMM_H