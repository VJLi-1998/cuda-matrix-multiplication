#include <iostream>
#include <iomanip>
#include <vector>
#include <tuple>
#include <functional>
#include <cmath>        // for std::sqrt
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

void run_benchmark(int M, int K, int N, int warmup = 5, int iterations = 10) {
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
    
    double flops = 2.0 * M * N * K;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << "\n";
    // 辅助统计函数：计算平均、最小、最大、标准差
    auto compute_stats = [](const std::vector<float>& times) {
        float sum = 0, min_val = times[0], max_val = times[0];
        for (float t : times) {
            sum += t;
            if (t < min_val) min_val = t;
            if (t > max_val) max_val = t;
        }
        float mean = sum / times.size();
        float variance = 0;
        for (float t : times) {
            float diff = t - mean;
            variance += diff * diff;
        }
        float stddev = std::sqrt(variance / times.size());
        return std::make_tuple(mean, min_val, max_val, stddev);
    };

    // cuBLAS 预热
    cublasHandle_t handle;
    cublasCreate(&handle);
    for (int i = 0; i < warmup; ++i) {
        cublas_sgemm_row_major(handle, M, K, N, d_A, d_B, d_C_cublas);
    }
    cudaDeviceSynchronize();

    // 测量 cuBLAS，记录每次时间
    std::vector<float> cublas_times;
    cublas_times.reserve(iterations);
    for (int i = 0; i < iterations; ++i) {
        float t = time_kernel([&]() {
            cublas_sgemm_row_major(handle, M, K, N, d_A, d_B, d_C_cublas);
        });
        cublas_times.push_back(t);
    }
    auto [cub_mean, cub_min, cub_max, cub_std] = compute_stats(cublas_times);

    double cub_tflops = flops / (cub_mean * 1e9);

    std::cout << "  cuBLAS:\tavg=" << cub_mean << " ms, min=" << cub_min
              << " ms, max=" << cub_max << " ms, std=" << cub_std << " ms, "
              << cub_tflops << " TFLOPS\n";

    for (int v = 1; v <= TOTAL_VERSION; ++v) {
        // 预热自定义核函数
        for (int i = 0; i < warmup; ++i) {
            launch_matrix_multiplication(d_A, d_B, d_C_mine, M, K, N, v);
        }
        cudaDeviceSynchronize();

        // 测量自定义核函数，记录每次时间
        std::vector<float> my_times;
        my_times.reserve(iterations);
        for (int i = 0; i < iterations; ++i) {
            float t = time_kernel([&]() {
                launch_matrix_multiplication(d_A, d_B, d_C_mine, M, K, N, v);
            });
            my_times.push_back(t);
        }

        auto [my_mean, my_min, my_max, my_std] = compute_stats(my_times);
        double my_tflops = flops / (my_mean * 1e9);
        std::cout  << "  Version " << v << ":\tavg=" << my_mean << " ms, min=" << my_min
                << " ms, max=" << my_max << " ms, std=" << my_std << " ms, "
                << my_tflops << " TFLOPS " << "(" << (cub_mean / my_mean) << ")\n";
    }


    cublasDestroy(handle);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C_mine); cudaFree(d_C_cublas);

}

int main() {
    std::vector<std::tuple<int,int,int>> sizes = {
        // {512, 256, 512},
        // {1024, 512, 1024},
        // {2048, 1024, 2048},
        {4096, 4096, 4096},
        // {768, 768, 768},          // Transformer 注意力
        // {3136, 64, 576},           // ResNet50 3x3 卷积
        // {128, 2048, 128},          // Transformer 线性层（示例尺寸，请根据实际需求调整）
    };

    for (auto [M, K, N] : sizes) {
        run_benchmark(M, K, N, 30, 50);
    }
    return 0;
}