#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "gemm.h"
#include "cublas_gemm.h"
#include <cstdlib>
#include <cmath>

// 随机初始化矩阵
void init_matrix(float* mat, int rows, int cols) {
    for (int i = 0; i < rows * cols; ++i) {
        mat[i] = static_cast<float>(rand()) / RAND_MAX;  // [0,1]
    }
}

// 比较两个矩阵是否近似相等
bool compare_matrices(const float* A, const float* B, int rows, int cols, float eps = 1e-4) {
    for (int i = 0; i < rows * cols; ++i) {
        if (fabs(A[i] - B[i]) > eps) {
            printf("Mismatch at index %d: %f vs %f\n", i, A[i], B[i]);
            return false;
        }
    }
    return true;
}

TEST(GEMMTest, CompareWithCublas) {
    const int M = 512;
    const int K = 256;
    const int N = 1024;

    size_t size_a = M * K * sizeof(float);
    size_t size_b = K * N * sizeof(float);
    size_t size_c = M * N * sizeof(float);

    float *h_A = (float*)malloc(size_a);
    float *h_B = (float*)malloc(size_b);
    float *h_C_cublas = (float*)malloc(size_c);
    float *h_C_mine = (float*)malloc(size_c);

    srand(12345);
    init_matrix(h_A, M, K);
    init_matrix(h_B, K, N);

    float *d_A, *d_B, *d_C_cublas, *d_C_mine;
    cudaMalloc(&d_A, size_a);
    cudaMalloc(&d_B, size_b);
    cudaMalloc(&d_C_cublas, size_c);
    cudaMalloc(&d_C_mine, size_c);

    cudaMemcpy(d_A, h_A, size_a, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size_b, cudaMemcpyHostToDevice);

    // 调用 cuBLAS (行主序封装)
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublas_sgemm_row_major(handle, M, K, N, d_A, d_B, d_C_cublas);
    cudaDeviceSynchronize();

    // 调用你的核函数
    launch_matrix_multiplication(d_A, d_B, d_C_mine, M, K, N);
    cudaDeviceSynchronize();

    // 拷贝回主机
    cudaMemcpy(h_C_cublas, d_C_cublas, size_c, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_C_mine, d_C_mine, size_c, cudaMemcpyDeviceToHost);

    EXPECT_TRUE(compare_matrices(h_C_cublas, h_C_mine, M, N));

    cublasDestroy(handle);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C_cublas); cudaFree(d_C_mine);
    free(h_A); free(h_B); free(h_C_cublas); free(h_C_mine);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}