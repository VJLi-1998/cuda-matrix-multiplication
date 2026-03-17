# 编译与运行
安装依赖

CUDA Toolkit（确保 nvcc 和 cuBLAS 可用）

Google Test（可通过包管理器安装，如 Ubuntu: sudo apt install libgtest-dev，或使用 CMake FetchContent 自动下载）


### 编译

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
```

### 运行单元测试

```bash
./test/test_gemm
```

### 运行性能基准

```bash
./benchmark/bench_gemm
```