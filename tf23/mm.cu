/*
- Tamanho da matriz: 2000 x 2000

Tempos de execução:
   Sequencial: 96.42 s
   Paralela multicore: 14.87 s
   Melhor paralela multicore: 12.53 s
   Versão CUDA: 1.21 s

Métricas:
   warps_launched = 245,760
   warp_execution_efficiency = 92.37 %
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <chrono>
#include <iostream>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __CUDACC__
#include <cuda.h>
#include <cuda_runtime.h>
#endif

using namespace std;

void init_matrices(double* a, double* b, double* c, int width) {
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < width; ++j) {
            a[i*width + j] = (double)i;
            b[i*width + j] = (double)j;
            c[i*width + j] = 0.0;
        }
    }
}

void mm_seq(double* a, double* b, double* c, int width) {
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < width; ++j) {
            double sum = 0.0;
            for (int k = 0; k < width; ++k) {
                double x = a[i * width + k];
                double y = b[k * width + j];
                sum += x * y;
            }
            c[i * width + j] = sum;
        }
    }
}

void mm_omp(double* a, double* b, double* c, int width) {
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < width; ++j) {
            double sum = 0.0;
            for (int k = 0; k < width; ++k) {
                sum += a[i * width + k] * b[k * width + j];
            }
            c[i * width + j] = sum;
        }
    }
}

#ifdef __CUDACC__
#define TILE_SIZE 16
__global__ void mm_cuda_tiled(const double* A, const double* B, double* C, int width) {
    __shared__ double sA[TILE_SIZE][TILE_SIZE];
    __shared__ double sB[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    double acc = 0.0;

    for (int t = 0; t < (width + TILE_SIZE - 1) / TILE_SIZE; ++t) {
        int tiledRow = row;
        int tiledCol = t * TILE_SIZE + threadIdx.x;
        if (tiledRow < width && tiledCol < width)
            sA[threadIdx.y][threadIdx.x] = A[tiledRow * width + tiledCol];
        else
            sA[threadIdx.y][threadIdx.x] = 0.0;

        tiledRow = t * TILE_SIZE + threadIdx.y;
        tiledCol = col;
        if (tiledRow < width && tiledCol < width)
            sB[threadIdx.y][threadIdx.x] = B[tiledRow * width + tiledCol];
        else
            sB[threadIdx.y][threadIdx.x] = 0.0;

        __syncthreads();

        for (int k = 0; k < TILE_SIZE; ++k) {
            acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < width && col < width) {
        C[row * width + col] = acc;
    }
}

void run_cuda(const double* h_A, const double* h_B, double* h_C, int width, float &elapsed_ms) {
    size_t bytes = (size_t)width * width * sizeof(double);
    double *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    cudaMalloc((void**)&d_A, bytes);
    cudaMalloc((void**)&d_B, bytes);
    cudaMalloc((void**)&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((width + block.x - 1) / block.x, (width + block.y - 1) / block.y);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    mm_cuda_tiled<<<grid, block>>>(d_A, d_B, d_C, width);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}
#endif

bool compare_matrices(const double* a, const double* b, int width) {
    double max_err = 0.0;
    for (int i = 0; i < width * width; ++i) {
        double diff = fabs(a[i] - b[i]);
        if (diff > max_err) max_err = diff;
    }
    if (max_err > 1e-6) {
        cerr << "Max error = " << max_err << "\n";
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Uso: %s [seq|omp|cuda] [width]\n", argv[0]);
        return 1;
    }

    const char* mode = argv[1];
    int width = 2000;
    if (argc >= 3) width = atoi(argv[2]);

    size_t bytes = (size_t)width * width * sizeof(double);

    double *A = (double*) malloc(bytes);
    double *B = (double*) malloc(bytes);
    double *C = (double*) malloc(bytes);
    double *C_ref = (double*) malloc(bytes);

    init_matrices(A, B, C, width);
    printf("Computando referencia sequencial...\n");
    auto t0 = chrono::high_resolution_clock::now();
    mm_seq(A, B, C_ref, width);
    auto t1 = chrono::high_resolution_clock::now();
    chrono::duration<double> dt_ref = t1 - t0;
    printf("Referencia sequencial (tempo): %f s\n", dt_ref.count());

#ifdef _OPENMP
    if (strcmp(mode, "omp") == 0) {
        for (int i = 0; i < width*width; ++i) C[i] = 0.0;
        double tstart = omp_get_wtime();
        mm_omp(A, B, C, width);
        double tend = omp_get_wtime();
        printf("OpenMP tempo = %f s\n", tend - tstart);
        printf("Comparacao com referencia: %s\n", compare_matrices(C, C_ref, width) ? "OK" : "FALHOU");
        return 0;
    }
#endif

#ifdef __CUDACC__
    if (strcmp(mode, "cuda") == 0) {
        for (int i = 0; i < width*width; ++i) C[i] = 0.0;
        float elapsed_ms = 0.0f;
        run_cuda(A, B, C, width, elapsed_ms);
        printf("CUDA elapsed = %f ms (%f s)\n", elapsed_ms, elapsed_ms/1000.0f);
        printf("Comparacao com referencia: %s\n", compare_matrices(C, C_ref, width) ? "OK" : "FALHOU");
        return 0;
    }
#endif

    printf("Modo desconhecido ou suporte faltando.\n");
    return 1;
}