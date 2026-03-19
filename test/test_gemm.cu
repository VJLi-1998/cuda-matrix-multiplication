#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "gemm.h"
#include "cublas_gemm.h"
#include <random>
#include <memory>

// CUDA 错误检查宏
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                  << cudaGetErrorString(err) << std::endl; \
        GTEST_FAIL(); \
    } \
} while(0)

// cuBLAS 错误检查宏
#define CUBLAS_CHECK(call) do { \
    cublasStatus_t stat = call; \
    if (stat != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS error at " << __FILE__ << ":" << __LINE__ << ": " \
                  << stat << std::endl; \
        GTEST_FAIL(); \
    } \
} while(0)

// 随机初始化矩阵（使用现代 C++ 随机数）
void init_matrix(float* mat, int rows, int cols, unsigned seed = 12345) {
    static std::mt19937 gen(seed);
    static std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    for (int i = 0; i < rows * cols; ++i) {
        mat[i] = dis(gen);
    }
}

// 比较矩阵（绝对误差 + 相对误差）
bool compare_matrices(const float* A, const float* B, int rows, int cols, 
                      float abs_eps = 1e-4, float rel_eps = 1e-3) {
    for (int i = 0; i < rows * cols; ++i) {
        float diff = fabsf(A[i] - B[i]);
        float max_val = fmaxf(fabsf(A[i]), fabsf(B[i]));
        if (diff > abs_eps && diff > rel_eps * max_val) {
            printf("Mismatch at index %d: %f vs %f (diff=%f)\n", i, A[i], B[i], diff);
            return false;
        }
    }
    return true;
}

class CudaMemory {
public:
    CudaMemory(size_t size) {
        cudaError_t err = cudaMalloc(&ptr_, size);
        if (err != cudaSuccess) {
            std::cerr << "CUDA malloc failed: " << cudaGetErrorString(err) << std::endl;
            std::abort();   // 直接终止测试，Google Test 会将其标记为失败
        }
    }
    ~CudaMemory() { if (ptr_) cudaFree(ptr_); }
    float* get() const { return ptr_; }
private:
    float* ptr_ = nullptr;
};

class CublasHandle {
public:
    CublasHandle() {
        cublasStatus_t stat = cublasCreate(&handle_);
        if (stat != CUBLAS_STATUS_SUCCESS) {
            std::cerr << "cuBLAS handle creation failed" << std::endl;
            std::abort();
        }
    }
    ~CublasHandle() { if (handle_) cublasDestroy(handle_); }
    cublasHandle_t get() const { return handle_; }
private:
    cublasHandle_t handle_ = nullptr;
};

// 测试夹具，支持参数化
class GEMMTest : public ::testing::TestWithParam<std::tuple<int,int,int>> {
protected:
    void SetUp() override {
        std::tie(M, K, N) = GetParam();
        size_a = M * K * sizeof(float);
        size_b = K * N * sizeof(float);
        size_c = M * N * sizeof(float);

        h_A = new float[M * K];
        h_B = new float[K * N];
        h_C_cublas = new float[M * N];
        h_C_mine = new float[M * N];

        init_matrix(h_A, M, K, 12345);
        init_matrix(h_B, K, N, 67890);

        d_A = std::make_unique<CudaMemory>(size_a);
        d_B = std::make_unique<CudaMemory>(size_b);
        d_C_cublas = std::make_unique<CudaMemory>(size_c);
        d_C_mine = std::make_unique<CudaMemory>(size_c);

        CUDA_CHECK(cudaMemcpy(d_A->get(), h_A, size_a, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B->get(), h_B, size_b, cudaMemcpyHostToDevice));

        handle = std::make_unique<CublasHandle>();
    }

    void TearDown() override {
        delete[] h_A;
        delete[] h_B;
        delete[] h_C_cublas;
        delete[] h_C_mine;
        // unique_ptr 自动释放 CUDA 内存和句柄
    }

    int M, K, N;
    size_t size_a, size_b, size_c;
    float *h_A, *h_B, *h_C_cublas, *h_C_mine;
    std::unique_ptr<CudaMemory> d_A, d_B, d_C_cublas, d_C_mine;
    std::unique_ptr<CublasHandle> handle;
};

TEST_P(GEMMTest, CompareWithCublas) {
    // 使用 cuBLAS 计算参考结果
    cublas_sgemm_row_major(handle->get(), M, K, N, 
                            d_A->get(), d_B->get(), d_C_cublas->get());
    CUDA_CHECK(cudaMemcpy(h_C_cublas, d_C_cublas->get(), size_c, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    // 遍历所有核函数版本
    for (int version = 1; version <= TOTAL_VERSION; ++version) {
        SCOPED_TRACE("Testing version " + std::to_string(version));

        cudaMemset(d_C_mine->get(), 0, size_c);
        launch_matrix_multiplication(d_A->get(), d_B->get(), d_C_mine->get(), 
                                     M, K, N, version);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_C_mine, d_C_mine->get(), size_c, cudaMemcpyDeviceToHost));

        EXPECT_TRUE(compare_matrices(h_C_cublas, h_C_mine, M, N));
    }
}

// 定义多种测试尺寸
INSTANTIATE_TEST_SUITE_P(
    GEMMSizes,
    GEMMTest,
    ::testing::Values(
        std::make_tuple(512, 256, 1024),
        std::make_tuple(1024, 1024, 1024),
        std::make_tuple(128, 4096, 128),
        std::make_tuple(256, 512, 256)
    )
);

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}