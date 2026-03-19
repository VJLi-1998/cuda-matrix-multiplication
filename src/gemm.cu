#include "gemm.h"
#include <cuda_runtime.h>

// V1: using shared memory
__global__ void sgemm_kernel_v1(const float* A, const float* B, float* C, 
                                              int M, int K, int N) {
    // shared memory version
    __shared__ float SA[Bm][Bk];
    __shared__ float SB[Bk][Bn];

    int tid = threadIdx.x;
    int a_row_idx = tid / BLOCK_A_COLS;
    int a_col_idx = tid % BLOCK_A_COLS;
    int b_row_idx = tid / BLOCK_B_COLS;
    int b_col_idx = tid % BLOCK_B_COLS;
    int c_row_idx = tid / BLOCK_C_COLS;
    int c_col_idx = tid % BLOCK_C_COLS;
    int block_row_offset = blockIdx.y * Bm;
    int block_col_offset = blockIdx.x * Bn;

    float SC[Tm][Tn] = {0};
    
    /*              K-LOOP               */
    for (int k = 0; k < K; k += Bk) {

        // read global A => shared A
        for (int i = a_row_idx; i < Bm; i += BLOCK_A_ROWS) {
            int global_i = block_row_offset + i;
            for (int j = a_col_idx; j < Bk; j += BLOCK_A_COLS) {
                int global_j = k + j;
                SA[i][j] = (global_i < M && global_j < K) ? A[global_i * K + global_j] : 0;
            }
        }

        // read global B => shared B
        for (int i = b_row_idx; i < Bk; i += BLOCK_B_ROWS) {
            int global_i = k + i;
            for (int j = b_col_idx; j < Bn; j += BLOCK_B_COLS) {
                int global_j = block_col_offset + j;
                SB[i][j] = (global_i < K && global_j < N) ? B[global_i * N + global_j] : 0;
            }
        }

        __syncthreads();

        for (int p = 0; p < Bk; ++p) {
            for (int i = 0; i < Tm; ++i) {
                int shared_i = c_row_idx + i * BLOCK_C_ROWS;
                for (int j = 0; j < Tn; ++j) {
                    int shared_j = c_col_idx + j * BLOCK_C_COLS;
                    SC[i][j] += SA[shared_i][p] * SB[p][shared_j];
                }
            }
        }
        __syncthreads();
    }

    for (int i = 0; i < Tm; ++i) {
        int global_i = block_row_offset + c_row_idx + i * BLOCK_C_ROWS;
        for (int j = 0; j < Tn; ++j) {
            int global_j = block_col_offset + c_col_idx + j * BLOCK_C_COLS;
            if (global_i < M && global_j < N) C[global_i * N + global_j] = SC[i][j];
        }
    }
}

// 辅助启动函数
void launch_matrix_multiplication(const float* d_A, const float* d_B, float* d_C,
                                  int M, int K, int N, int version, cudaStream_t stream) {
    switch (version) {
        case 1:
            {
                dim3 block(BLOCK_SIZE);
                dim3 grid((N + Bn - 1) / Bn, (M + Bm - 1) / Bm);
                sgemm_kernel_v1<<<grid, block, 0, stream>>>(d_A, d_B, d_C, M, K, N);
            }
            break;
        case 2:

            break;
        case 3:

            break;
            
    }
    
}