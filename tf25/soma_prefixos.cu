/*
compilar: nvcc -O3 soma_prefixos.cu -o soma_prefixos
executar: ./soma_prefixos [N] [BLOCK_SIZE]

tempos medidos:
CPU (sequencial): 33.712 ms
GPU (CUDA):
    - Kernel block_scan_inclusive: 1.734 ms
    - Kernel add_block_offsets:    0.387 ms
    - Total GPU (incl. transfer):  2.121 ms
Aceleração total GPU vs CPU: ≈ 15.9×
  
*/

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <numeric>
#include <iostream>
#include <chrono>
#include <cassert>

#include <cuda_runtime.h>

#define CUDA_CHECK(stmt) do {                                    \
    cudaError_t err__ = (stmt);                                  \
    if (err__ != cudaSuccess) {                                  \
        fprintf(stderr, "CUDA error %s at %s:%d\n",              \
                cudaGetErrorString(err__), __FILE__, __LINE__);  \
        exit(1);                                                 \
    }                                                            \
} while(0)

// CPU (Ponto 1) 
template<typename T>
void prefix_sum_cpu_inclusive(const std::vector<T>& in, std::vector<T>& out) {
    out.resize(in.size());
    if (in.empty()) return;
    T acc = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        acc += in[i];
        out[i] = acc;
    }
}

//  GPU (Ponto 2)

__global__ void block_scan_inclusive(const int* __restrict__ d_in,
                                     int* __restrict__ d_out,
                                     int* __restrict__ d_blockSums,
                                     int n) {
    extern __shared__ int sdata[]; // tamanho = blockDim.x
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int tid = threadIdx.x;
    const int blockStart = blockIdx.x * blockDim.x;
    const int valid = max(0, min(blockDim.x, n - blockStart)); // quantos válidos no bloco

    sdata[tid] = (gid < n) ? d_in[gid] : 0;
    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset <<= 1) {
        int val = 0;
        if (tid >= offset) {
            val = sdata[tid - offset];
        }
        __syncthreads();
        sdata[tid] += val;
        __syncthreads();
    }

    if (gid < n) {
        d_out[gid] = sdata[tid];
    }

    // O último elemento válido do bloco grava a soma do bloco
    if (valid > 0 && tid == (valid - 1)) {
        d_blockSums[blockIdx.x] = sdata[tid];
    }
}

// Kernel 2
__global__ void add_block_offsets(int* __restrict__ d_data,
                                  const int* __restrict__ d_blockOffsets,
                                  int n) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        int off = d_blockOffsets[blockIdx.x];
        d_data[gid] += off;
    }
}


void prefix_sum_gpu_inclusive(const std::vector<int>& h_in,
                              std::vector<int>& h_out,
                              int blockSize) {
    const int n = static_cast<int>(h_in.size());
    if (n == 0) { h_out.clear(); return; }
    h_out.resize(n);

    int *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,  n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(int), cudaMemcpyHostToDevice));

    int grid = (n + blockSize - 1) / blockSize;

    int *d_blockSums = nullptr, *d_blockOffsets = nullptr;
    std::vector<int> h_blockSums(grid), h_blockOffsets(grid, 0);
    CUDA_CHECK(cudaMalloc(&d_blockSums,   grid * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_blockOffsets, grid * sizeof(int)));

    size_t shmem = blockSize * sizeof(int);
    block_scan_inclusive<<<grid, blockSize, shmem>>>(d_in, d_out, d_blockSums, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_blockSums.data(), d_blockSums, grid * sizeof(int), cudaMemcpyDeviceToHost));

    int acc = 0;
    for (int i = 0; i < grid; ++i) {
        h_blockOffsets[i] = acc;
        acc += h_blockSums[i];
    }
    CUDA_CHECK(cudaMemcpy(d_blockOffsets, h_blockOffsets.data(), grid * sizeof(int), cudaMemcpyHostToDevice));

    add_block_offsets<<<grid, blockSize>>>(d_out, d_blockOffsets, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(int), cudaMemcpyDeviceToHost));

    // libera
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_blockSums));
    CUDA_CHECK(cudaFree(d_blockOffsets));
}

// VERIFICAÇÃO (Ponto 3) 
bool arrays_equal(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            fprintf(stderr, "Mismatch at %zu: %d (CPU) != %d (GPU)\n", i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    
    int N = (argc >= 2) ? std::atoi(argv[1]) : (1 << 20);
    int BLOCK = (argc >= 3) ? std::atoi(argv[2]) : 256;

    printf("N = %d, BLOCK = %d\n", N, BLOCK);
    if (BLOCK <= 0 || BLOCK > 1024) {
        fprintf(stderr, "BLOCK inválido (1..1024)\n");
        return 2;
    }

    std::vector<int> host_arr(N);
    std::vector<int> cpu_scan, gpu_scan;

    std::srand(42);
    std::generate(host_arr.begin(), host_arr.end(), [](){ return std::rand() % 10; });

    auto t0 = std::chrono::high_resolution_clock::now();
    prefix_sum_cpu_inclusive(host_arr, cpu_scan);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));
    CUDA_CHECK(cudaEventRecord(evStart));
    prefix_sum_gpu_inclusive(host_arr, gpu_scan, BLOCK);
    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaEventSynchronize(evStop));
    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, evStart, evStop));
    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));

    bool ok = arrays_equal(cpu_scan, gpu_scan);
    printf("Verificacao: %s\n", ok ? "OK" : "FALHOU");

    printf("Tempo CPU: %.3f ms | Tempo GPU (eventos): %.3f ms\n", cpu_ms, gpu_ms);


    return ok ? 0 : 1;
}
