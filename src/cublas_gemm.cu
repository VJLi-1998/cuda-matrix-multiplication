#include "cublas_gemm.h"
#include <stdexcept>

void cublas_sgemm_row_major(cublasHandle_t handle,
                             int M, int K, int N,
                             const float* d_A, const float* d_B, float* d_C,
                             float alpha, float beta) {
    // 行主序矩阵乘法 C = A * B 等价于列主序下的 C^T = B^T * A^T
    // 因此调用 cublasSgemm 计算 D = B^T * A^T，结果 D 就是 C^T，且内存布局与行主序 C 一致
    cublasStatus_t stat = cublasSgemm(handle,
                                      CUBLAS_OP_N, CUBLAS_OP_N,
                                      N, M, K,
                                      &alpha,
                                      d_B, N,    // B^T 的 leading dimension = N (原B的列数)
                                      d_A, K,    // A^T 的 leading dimension = K (原A的列数)
                                      &beta,
                                      d_C, N);   // C^T 的 leading dimension = N
    if (stat != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasSgemm failed");
    }
}