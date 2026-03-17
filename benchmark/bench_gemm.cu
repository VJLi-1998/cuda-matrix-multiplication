#include <iostream>
#include <iomanip>
#include <vector>
#include <tuple>
#include <functional>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "gemm.h"
#include "cublas_gemm.h"

// 计时函数：执行 kernel_launch 并返回耗时（毫秒）
float time_kernel(const std::function<void()>& kernel_launch) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    kernel_launch();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms;
}

void run_benchmark(int M, int K, int N, int iterations = 10) {
    size_t size_a = M * K * sizeof(float);
    size_t size_b = K * N * sizeof(float);
    size_t size_c = M * N * sizeof(float);

    float *d_A, *d_B, *d_C_mine, *d_C_cublas;
    cudaMalloc(&d_A, size_a);
    cudaMalloc(&d_B, size_b);
    cudaMalloc(&d_C_mine, size_c);
    cudaMalloc(&d_C_cublas, size_c);

    // 简单初始化（实际应用中应使用随机数，但性能测试对数值不敏感）
    cudaMemset(d_A, 0, size_a);
    cudaMemset(d_B, 0, size_b);

    // 预热
    launch_matrix_multiplication(d_A, d_B, d_C_mine, M, K, N);
    cudaDeviceSynchronize();

    // 测量你的核函数
    float my_time = 0;
    for (int i = 0; i < iterations; ++i) {
        my_time += time_kernel([&]() {
            launch_matrix_multiplication(d_A, d_B, d_C_mine, M, K, N);
        });
    }
    my_time /= iterations;

    // cuBLAS 预热
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublas_sgemm_row_major(handle, M, K, N, d_A, d_B, d_C_cublas);
    cudaDeviceSynchronize();

    // 测量 cuBLAS
    float cublas_time = 0;
    for (int i = 0; i < iterations; ++i) {
        cublas_time += time_kernel([&]() {
            cublas_sgemm_row_major(handle, M, K, N, d_A, d_B, d_C_cublas);
        });
    }
    cublas_time /= iterations;

    cublasDestroy(handle);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C_mine); cudaFree(d_C_cublas);

    // 计算 TFLOPS: 2 * M * N * K 次浮点运算
    double flops = 2.0 * M * N * K;
    double my_tflops = flops / (my_time * 1e6);      // ms -> s: /1000, 再乘1e-12 得 TFLOPS，合并后 /1e6
    double cublas_tflops = flops / (cublas_time * 1e6);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << "\n";
    std::cout << "  My kernel:   " << my_time << " ms, " << my_tflops << " TFLOPS\n";
    std::cout << "  cuBLAS:      " << cublas_time << " ms, " << cublas_tflops << " TFLOPS\n";
    std::cout << "  Speedup:     " << (cublas_time / my_time) << "x\n\n";
}

int main() {
    std::vector<std::tuple<int,int,int>> sizes = {
        {512, 256, 512},
        {1024, 512, 1024},
        {2048, 1024, 2048},
        {4096, 4096, 4096}
    };

    for (auto [M, K, N] : sizes) {
        run_benchmark(M, K, N);
    }
    return 0;
}