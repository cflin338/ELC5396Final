// dtv_grad_desc.cu
// Compile: nvcc dtv_grad_desc.cu -O3 -arch=sm_70 -o dtv_grad_desc
// Example run: ./dtv_grad_desc

#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cassert>


#include <cuda_runtime.h>
#include <cmath>
#include <iostream>

// ===== Kernel to compute discrete TV gradient =====
__global__
void dTV_kernel(const float* __restrict__ recon, float* __restrict__ grad, int N, float epsilon) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= N || y >= N) return;

    int idx = y * N + x;

    float dx = 0.0f, dy = 0.0f;

    if (x < N - 1) dx = recon[y * N + (x + 1)] - recon[idx];
    if (y < N - 1) dy = recon[(y + 1) * N + x] - recon[idx];

    grad[idx] = dx / sqrtf(dx * dx + dy * dy + epsilon);
    grad[idx] += dy / sqrtf(dx * dx + dy * dy + epsilon);
}

// ===== Warp reduction for norm computation =====
__inline__ __device__
float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

// ===== Block reduction for norm computation =====
__global__
void norm_reduce_kernel(const float* __restrict__ vec, float* __restrict__ result, int size) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    while (idx < size) {
        sum += vec[idx] * vec[idx];
        idx += blockDim.x * gridDim.x;
    }

    sum = warpReduceSum(sum);
    if ((tid & 31) == 0) sdata[tid / 32] = sum;
    __syncthreads();

    if (tid < 8) {
        sum = (tid < (blockDim.x / 32)) ? sdata[tid] : 0.0f;
        sum = warpReduceSum(sum);
        if (tid == 0) atomicAdd(result, sum);
    }
}

// ===== Kernel to normalize a vector =====
__global__
void normalize_kernel(float* vec, float norm_val, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) vec[idx] /= norm_val;
}

// ===== Kernel to update recon =====
__global__
void update_kernel(float* recon, const float* grad, float alpha, float step, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) recon[idx] -= alpha * step * grad[idx];
}

// ===== Host function to compute dTV =====
void dTV(const float* recon_d, float* grad_d, int N, float epsilon, dim3 grid, dim3 block) {
    dTV_kernel<<<grid, block>>>(recon_d, grad_d, N, epsilon);
}

// ===== Main gradient descent loop =====
void gradient_descent(float* recon_d, int N, float epsilon, float alpha, float step, int GradDescSteps) {
    int size = N * N;
    float* grad_d;
    cudaMalloc(&grad_d, size * sizeof(float));

    dim3 block2d(16, 16);
    dim3 grid2d((N + 15) / 16, (N + 15) / 16);

    int threads1d = 256;
    int blocks1d = (size + threads1d - 1) / threads1d;

    for (int m = 0; m < GradDescSteps; m++) {
        // 1. Compute dTV
        dTV(recon_d, grad_d, N, epsilon, grid2d, block2d);

        // 2. Compute norm
        float* norm_d;
        cudaMalloc(&norm_d, sizeof(float));
        cudaMemset(norm_d, 0, sizeof(float));
        norm_reduce_kernel<<<blocks1d, threads1d>>>(grad_d, norm_d, size);

        float norm_val;
        cudaMemcpy(&norm_val, norm_d, sizeof(float), cudaMemcpyDeviceToHost);
        norm_val = sqrtf(norm_val);
        cudaFree(norm_d);

        // 3. Normalize gradient
        normalize_kernel<<<blocks1d, threads1d>>>(grad_d, norm_val, size);

        // 4. Update reconstruction
        update_kernel<<<blocks1d, threads1d>>>(recon_d, grad_d, alpha, step, size);
    }

    cudaFree(grad_d);
}
