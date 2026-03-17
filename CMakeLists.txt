cmake_minimum_required(VERSION 3.18)
project(MatrixMulBenchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 CUDA 和 cuBLAS
find_package(CUDAToolkit REQUIRED)

# 查找 Google Test (如果未安装，可使用 FetchContent 自动下载)
find_package(GTest REQUIRED)

# 定义核函数库
add_library(gemm_kernel src/gemm.cu)
target_include_directories(gemm_kernel PUBLIC include)

# 定义 cuBLAS 封装库
add_library(cublas_wrapper src/cublas_gemm.cu)
target_include_directories(cublas_wrapper PUBLIC include)
target_link_libraries(cublas_wrapper PRIVATE CUDA::cublas)

# 添加测试子目录
add_subdirectory(test)
add_subdirectory(benchmark)