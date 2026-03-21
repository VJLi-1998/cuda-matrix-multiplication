#include "gemm.h"
#include <cuda_runtime.h>
#include <stdio.h>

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


// V2: using shared memory + FLOAT4 reading
__global__ void sgemm_kernel_v2(const float* A, const float* B, float* C, 
                                              int M, int K, int N) {
    // shared memory version
    __shared__ float SA[Bk][Bm];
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
                SA[j][i] = (global_i < M && global_j < K) ? A[global_i * K + global_j] : 0;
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

        float regA[Tm] = {0};
        float regB[Tn] = {0};

        for (int p = 0; p < Bk; ++p) {
            for (int i = 0;  i < Tm / 4; ++i) {
                int shared_i = (c_row_idx + i * BLOCK_C_ROWS) * 4;
                FLOAT4(regA[i * 4]) = FLOAT4(SA[p][shared_i]);
            }            
            for (int j = 0;  j < Tn / 4; ++j) {
                int shared_j = (c_col_idx + j * BLOCK_C_COLS) * 4;
                FLOAT4(regB[j * 4]) = FLOAT4(SB[p][shared_j]);
            }
            for (int i = 0; i < Tm; ++i) {
                for (int j = 0; j < Tn; ++j) {
                    SC[i][j] += regA[i] * regB[j];
                }
            }
        }
        __syncthreads();
    }

    for (int i = 0; i < Tm; ++i) {
        int global_i = block_row_offset + 4 * c_row_idx + i / 4 * 4 *  BLOCK_C_ROWS + i % 4;
        for (int j = 0; j < Tn; ++j) {
            int global_j = block_col_offset + 4 * c_col_idx + j / 4 * 4 * BLOCK_C_COLS + j % 4;
            if (global_i < M && global_j < N) C[global_i * N + global_j] = SC[i][j];
        }
    }
}



// V3: operation optimize / loop optimize
__global__ void sgemm_kernel_v3(const float* A, const float* B, float* C, 
                                              int M, int K, int N) {
    // shared memory version
    __shared__ float SA[Bk][Bm];
    __shared__ float SB[Bk][Bn];

    int tid = threadIdx.x;
    int a_row_idx = tid >> LOG2_BLOCK_A_COLS; // tid / BLOCK_A_COLS;
    int a_col_idx = tid & (BLOCK_A_COLS - 1); // tid % BLOCK_A_COLS;
    int b_row_idx = tid >> LOG2_BLOCK_B_COLS; // tid / BLOCK_B_COLS;
    int b_col_idx = tid & (BLOCK_B_COLS - 1); // tid % BLOCK_B_COLS;
    int c_row_idx = tid >> LOG2_BLOCK_C_COLS; // tid / BLOCK_C_COLS;
    int c_col_idx = tid & (BLOCK_C_COLS - 1); // tid % BLOCK_C_COLS;
    int block_row_offset = blockIdx.y * Bm;
    int block_col_offset = blockIdx.x * Bn;

    float SC[Tm][Tn] = {0};
    
    /*              K-LOOP               */
#pragma unroll
    for (int k = 0; k < K; k += Bk) {

        // read global A => shared A, set the i / j = 0, and the compiler knows # of loop
#pragma unroll
        for (int i = 0; i < Bm; i += BLOCK_A_ROWS) {
            int global_i = block_row_offset + i + a_row_idx;
#pragma unroll
            for (int j = 0; j < Bk; j += BLOCK_A_COLS) {
                int global_j = k + j + a_col_idx;
                SA[j + a_col_idx][i + a_row_idx] = (global_i < M && global_j < K) ? A[global_i * K + global_j] : 0;
            }
        }

        // read global B => shared B, set the i / j = 0, and the compiler knows # of loop
#pragma unroll
        for (int i = 0; i < Bk; i += BLOCK_B_ROWS) {
            int global_i = k + i + b_row_idx;
#pragma unroll
            for (int j = 0; j < Bn; j += BLOCK_B_COLS) {
                int global_j = block_col_offset + j + b_col_idx;
                SB[i + b_row_idx][j + b_col_idx] = (global_i < K && global_j < N) ? B[global_i * N + global_j] : 0;
            }
        }

        __syncthreads();

        float regA[Tm] = {0};
        float regB[Tn] = {0};
#pragma unroll
        for (int p = 0; p < Bk; ++p) {
#pragma unroll
            for (int i = 0;  i < Tm / 4; ++i) {
                int shared_i = (c_row_idx + i * BLOCK_C_ROWS) * 4;
                FLOAT4(regA[i * 4]) = FLOAT4(SA[p][shared_i]);
            }
#pragma unroll 
            for (int j = 0;  j < Tn / 4; ++j) {
                int shared_j = (c_col_idx + j * BLOCK_C_COLS) * 4;
                FLOAT4(regB[j * 4]) = FLOAT4(SB[p][shared_j]);
            }
#pragma unroll
            for (int i = 0; i < Tm; ++i) {
#pragma unroll
                for (int j = 0; j < Tn; ++j) {
                    SC[i][j] += regA[i] * regB[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < Tm; ++i) {
        int global_i = block_row_offset + (c_row_idx << 2) + (i >> 2 << 2) *  BLOCK_C_ROWS + (i & 3);
#pragma unroll
        for (int j = 0; j < Tn; ++j) {
            int global_j = block_col_offset + (c_col_idx << 2) + (j >> 2 << 2) * BLOCK_C_COLS + (j & 3);
            if (global_i < M && global_j < N) C[global_i * N + global_j] = SC[i][j];
        }
    }
}


// V4: bank conflict optimize
__global__ void sgemm_kernel_v4(const float* A, const float* B, float* C, 
                                              int M, int K, int N) {
    // shared memory version
    __shared__ float SA[Bk][Bm];
    __shared__ float SB[Bk][Bn];

    int tid = threadIdx.x;
    int a_row_idx = tid >> LOG2_BLOCK_A_COLS; // tid / BLOCK_A_COLS;
    int a_col_idx = tid & (BLOCK_A_COLS - 1); // tid % BLOCK_A_COLS;
    int b_row_idx = tid >> LOG2_BLOCK_B_COLS; // tid / BLOCK_B_COLS;
    int b_col_idx = tid & (BLOCK_B_COLS - 1); // tid % BLOCK_B_COLS;
    int c_row_idx = tid >> LOG2_BLOCK_C_COLS; // tid / BLOCK_C_COLS;
    int c_col_idx = tid & (BLOCK_C_COLS - 1); // tid % BLOCK_C_COLS;
    int block_row_offset = blockIdx.y * Bm;
    int block_col_offset = blockIdx.x * Bn;

    float SC[Tm][Tn] = {0};
    
    /*              K-LOOP               */
#pragma unroll
    for (int k = 0; k < K; k += Bk) {

        // read global A => shared A, set the i / j = 0, and the compiler knows # of loop
#pragma unroll
        for (int i = 0; i < Bm; i += BLOCK_A_ROWS) {
            int global_i = block_row_offset + i + a_row_idx;
#pragma unroll
            for (int j = 0; j < Bk; j += BLOCK_A_COLS) {
                int global_j = k + j + a_col_idx;
                SA[j + a_col_idx][(i + a_row_idx) ^ ((j + a_col_idx) << 2)] = (global_i < M && global_j < K) ? A[global_i * K + global_j] : 0;
            }
        }

        // read global B => shared B, set the i / j = 0, and the compiler knows # of loop
#pragma unroll
        for (int i = 0; i < Bk; i += BLOCK_B_ROWS) {
            int global_i = k + i + b_row_idx;
#pragma unroll
            for (int j = 0; j < Bn; j += BLOCK_B_COLS) {
                int global_j = block_col_offset + j + b_col_idx;
                SB[i + b_row_idx][j + b_col_idx] = (global_i < K && global_j < N) ? B[global_i * N + global_j] : 0;
            }
        }

        __syncthreads();

        float regA[Tm] = {0};
        float regB[Tn] = {0};
#pragma unroll
        for (int p = 0; p < Bk; ++p) {
#pragma unroll
            for (int i = 0;  i < Tm / 4; ++i) {
                int shared_i = (c_row_idx + i * BLOCK_C_ROWS) * 4;
                FLOAT4(regA[i * 4]) = FLOAT4(SA[p][shared_i ^ (p << 2)]);
            }
#pragma unroll 
            for (int j = 0;  j < Tn / 4; ++j) {
                int shared_j = (c_col_idx + j * BLOCK_C_COLS) * 4;
                FLOAT4(regB[j * 4]) = FLOAT4(SB[p][shared_j]);
            }
#pragma unroll
            for (int i = 0; i < Tm; ++i) {
#pragma unroll
                for (int j = 0; j < Tn; ++j) {
                    SC[i][j] += regA[i] * regB[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < Tm; ++i) {
        int global_i = block_row_offset + (c_row_idx << 2) + (i >> 2 << 2) *  BLOCK_C_ROWS + (i & 3);
#pragma unroll
        for (int j = 0; j < Tn; ++j) {
            int global_j = block_col_offset + (c_col_idx << 2) + (j >> 2 << 2) * BLOCK_C_COLS + (j & 3);
            if (global_i < M && global_j < N) C[global_i * N + global_j] = SC[i][j];
        }
    }
}


// V5: double buffer
__global__ void sgemm_kernel_v5(const float* A, const float* B, float* C, 
                                              int M, int K, int N) {
    // shared memory version
    __shared__ float SA[2][Bk][Bm];
    __shared__ float SB[2][Bk][Bn];

    int tid = threadIdx.x;
    int a_row_idx = tid >> LOG2_BLOCK_A_COLS; // tid / BLOCK_A_COLS;
    int a_col_idx = tid & (BLOCK_A_COLS - 1); // tid % BLOCK_A_COLS;
    int b_row_idx = tid >> LOG2_BLOCK_B_COLS; // tid / BLOCK_B_COLS;
    int b_col_idx = tid & (BLOCK_B_COLS - 1); // tid % BLOCK_B_COLS;
    int c_row_idx = tid >> LOG2_BLOCK_C_COLS; // tid / BLOCK_C_COLS;
    int c_col_idx = tid & (BLOCK_C_COLS - 1); // tid % BLOCK_C_COLS;
    int block_row_offset = blockIdx.y * Bm;
    int block_col_offset = blockIdx.x * Bn;

    float SC[Tm][Tn] = {0};
    
    int cur_buffer = 0;
    // double buffer pre-load
#pragma unroll
    for (int i = 0; i < Bm; i += BLOCK_A_ROWS) {
        int global_i = block_row_offset + i + a_row_idx;
#pragma unroll
        for (int j = 0; j < Bk; j += BLOCK_A_COLS) {
            int global_j = 0 + j + a_col_idx;
            SA[cur_buffer][j + a_col_idx][(i + a_row_idx) ^ ((j + a_col_idx) << 2)] = (global_i < M && global_j < K) ? A[global_i * K + global_j] : 0;
        }
    }

        // read global B => shared B, set the i / j = 0, and the compiler knows # of loop
#pragma unroll
    for (int i = 0; i < Bk; i += BLOCK_B_ROWS) {
        int global_i = 0 + i + b_row_idx;
#pragma unroll
        for (int j = 0; j < Bn; j += BLOCK_B_COLS) {
            int global_j = block_col_offset + j + b_col_idx;
            SB[cur_buffer][i + b_row_idx][j + b_col_idx] = (global_i < K && global_j < N) ? B[global_i * N + global_j] : 0;
        }
    }

    __syncthreads();

    /*              K-LOOP               */
#pragma unroll
    for (int k = Bk; k < K; k += Bk) {

        // read global A => shared A, set the i / j = 0, and the compiler knows # of loop
#pragma unroll
        for (int i = 0; i < Bm; i += BLOCK_A_ROWS) {
            int global_i = block_row_offset + i + a_row_idx;
#pragma unroll
            for (int j = 0; j < Bk; j += BLOCK_A_COLS) {
                int global_j = k + j + a_col_idx;
                SA[cur_buffer ^ 1][j + a_col_idx][(i + a_row_idx) ^ ((j + a_col_idx) << 2)] = (global_i < M && global_j < K) ? A[global_i * K + global_j] : 0;
            }
        }

        // read global B => shared B, set the i / j = 0, and the compiler knows # of loop
#pragma unroll
        for (int i = 0; i < Bk; i += BLOCK_B_ROWS) {
            int global_i = k + i + b_row_idx;
#pragma unroll
            for (int j = 0; j < Bn; j += BLOCK_B_COLS) {
                int global_j = block_col_offset + j + b_col_idx;
                SB[cur_buffer^1][i + b_row_idx][j + b_col_idx] = (global_i < K && global_j < N) ? B[global_i * N + global_j] : 0;
            }
        }

        float regA[Tm] = {0};
        float regB[Tn] = {0};
#pragma unroll
        for (int p = 0; p < Bk; ++p) {
#pragma unroll
            for (int i = 0;  i < Tm / 4; ++i) {
                int shared_i = (c_row_idx + i * BLOCK_C_ROWS) * 4;
                FLOAT4(regA[i * 4]) = FLOAT4(SA[cur_buffer][p][shared_i ^ (p << 2)]);
            }
#pragma unroll 
            for (int j = 0;  j < Tn / 4; ++j) {
                int shared_j = (c_col_idx + j * BLOCK_C_COLS) * 4;
                FLOAT4(regB[j * 4]) = FLOAT4(SB[cur_buffer][p][shared_j]);
            }
#pragma unroll
            for (int i = 0; i < Tm; ++i) {
#pragma unroll
                for (int j = 0; j < Tn; ++j) {
                    SC[i][j] += regA[i] * regB[j];
                }
            }
        }
        cur_buffer ^= 1; // swap buffer
        __syncthreads();
    }

    // doble buffer last buffer compute
    {
        float regA[Tm] = {0};
        float regB[Tn] = {0};
#pragma unroll
        for (int p = 0; p < Bk; ++p) {
#pragma unroll
            for (int i = 0;  i < Tm / 4; ++i) {
                int shared_i = (c_row_idx + i * BLOCK_C_ROWS) * 4;
                FLOAT4(regA[i * 4]) = FLOAT4(SA[cur_buffer][p][shared_i ^ (p << 2)]);
            }
#pragma unroll 
            for (int j = 0;  j < Tn / 4; ++j) {
                int shared_j = (c_col_idx + j * BLOCK_C_COLS) * 4;
                FLOAT4(regB[j * 4]) = FLOAT4(SB[cur_buffer][p][shared_j]);
            }
#pragma unroll
            for (int i = 0; i < Tm; ++i) {
#pragma unroll
                for (int j = 0; j < Tn; ++j) {
                    SC[i][j] += regA[i] * regB[j];
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < Tm; ++i) {
        int global_i = block_row_offset + (c_row_idx << 2) + (i >> 2 << 2) *  BLOCK_C_ROWS + (i & 3);
#pragma unroll
        for (int j = 0; j < Tn; ++j) {
            int global_j = block_col_offset + (c_col_idx << 2) + (j >> 2 << 2) * BLOCK_C_COLS + (j & 3);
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
            {
                dim3 block(BLOCK_SIZE);
                dim3 grid((N + Bn - 1) / Bn, (M + Bm - 1) / Bm);
                sgemm_kernel_v2<<<grid, block, 0, stream>>>(d_A, d_B, d_C, M, K, N);
            }
            break;
        case 3:
            {
                dim3 block(BLOCK_SIZE);
                dim3 grid((N + Bn - 1) / Bn, (M + Bm - 1) / Bm);
                sgemm_kernel_v3<<<grid, block, 0, stream>>>(d_A, d_B, d_C, M, K, N);
            }
            break;
        case 4:
            {
                dim3 block(BLOCK_SIZE);
                dim3 grid((N + Bn - 1) / Bn, (M + Bm - 1) / Bm);
                sgemm_kernel_v4<<<grid, block, 0, stream>>>(d_A, d_B, d_C, M, K, N);
            }
            break;
        case 5:
            {
                dim3 block(BLOCK_SIZE);
                dim3 grid((N + Bn - 1) / Bn, (M + Bm - 1) / Bm);
                sgemm_kernel_v5<<<grid, block, 0, stream>>>(d_A, d_B, d_C, M, K, N);
            }
            break;
        default:
            fprintf(stderr, "Invalid version number: %d\n", version);
            exit(EXIT_FAILURE);

    }
    
}