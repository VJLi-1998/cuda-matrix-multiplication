add_executable(test_gemm test_gemm.cu)
target_link_libraries(test_gemm PRIVATE gemm_kernel cublas_wrapper GTest::gtest_main)
enable_testing()
add_test(NAME GEMMTest COMMAND test_gemm)