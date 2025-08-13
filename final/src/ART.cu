#include "ART.h"
#include <iostream>
#include <numeric>
#include <algorithm>
using namespace std;


void ART::reconstruct(const ProblemSetup& problem, const PM_ARTTV& pm, float* recon_out) 
{
    int size = problem.N * problem.N;
    assert(pm.NData > 0);
    assert(pm.initial_h != nullptr);

    int N = problem.N;
    float mse;

    // Allocate recon array and copy initial
    float* recon = (float*)malloc(size * sizeof(float));
    memcpy(recon, pm.initial_h, size * sizeof(float));

    Timer timer;
    int num_projections = problem.num_angles * problem.bins;
    for (int iter = 0; iter < pm.Iterations; ++iter) {
        // Copy recon to prev_reconstruction
        float* prev_reconstruction = (float*)malloc(size * sizeof(float));
        memcpy(prev_reconstruction, recon, size * sizeof(float));

        // Data projection step
        startTime(&timer);
        for (int m = 0; m < pm.NData; ++m) {
            int proj_idx = problem.proj_order_h[m];
            assert(proj_idx < num_projections);

            // Ai is the proj_idx-th row of A_h, flattened row-major matrix
            const float* Ai = &problem.A_h[proj_idx * size];

            // compute norm of Ai
            float AiNorm = 0.0f;
            for (int i = 0; i < size; ++i) {
                AiNorm += Ai[i] * Ai[i];
            }
            AiNorm = sqrtf(AiNorm);

            if (AiNorm > 0) {
                float p = problem.projections_h[proj_idx];

                // dot product Ai' * recon
                float dot = 0.0f;
                for (int i = 0; i < size; ++i) {
                    dot += Ai[i] * recon[i];
                }

                // Update recon
                float scale = (p - dot) / (AiNorm * AiNorm);
                for (int i = 0; i < size; ++i) {
                    recon[i] += Ai[i] * scale;
                }
            }
        }
        stopTime(&timer);
        if (iter == 0) printf("ART Iteration done with %i steps for 1 iteration: %f s\n", pm.NData, elapsedTime(timer));

        // Positivity step
        for (int i = 0; i < size; ++i) {
            if (recon[i] < 0.0f) {
                recon[i] = 0.0f;
            }
        }
        // Gradient descent initialization
        float diff_norm = 0.0f;
        for (int i = 0; i < size; ++i) {
            float d = recon[i] - prev_reconstruction[i];
            diff_norm += d * d;
        }
        diff_norm = sqrtf(diff_norm);

        float curr_dist = diff_norm / sqrtf((float)size);

        mse = 0.0f;
        for (int i = 0; i < size; ++i) {
            float diff = recon[i] - problem.truth_h[i];
            mse += diff * diff;
        }

        if (curr_dist < pm.exit_error) {
            printf("Exit Condition Met, Iteration %d Error: %f\n", iter + 1, mse / size);
            free(prev_reconstruction);
            break; // early exit
        }
        startTime(&timer);
        GradientDescent::gradientDescentStep(recon, N, pm.epsilon, pm.alpha, diff_norm, pm.GradDescSteps);
        stopTime(&timer);
        if (iter == 0) printf("Gradient Descent done with %i iterations: %f s\n", pm.GradDescSteps,elapsedTime(timer));
        free(prev_reconstruction);
        
    }

    // Copy final recon to output
    memcpy(recon_out, recon, size * sizeof(float));
    free(recon);
}


void GradientDescent::gradientDescentStep(float* recon, int N, float epsilon, float alpha, float grad_desc_size, int steps) 
{
    int size = N * N;
    // Timer timer;
    // startTime(&timer);
    for (int step = 0; step < steps; ++step) {
        float* v = dTV(recon, N, epsilon);

        // normalize v
        float norm_v = 0.0f;
        for (int i = 0; i < size; ++i) norm_v += v[i] * v[i];
        norm_v = sqrtf(norm_v);
        if (norm_v > 0) {
            for (int i = 0; i < size; ++i) {
                v[i] /= norm_v;
            }
        }

        for (int i = 0; i < size; ++i) {
            recon[i] -= alpha * grad_desc_size * v[i];
        }

        free(v);
        
    }
}

float* GradientDescent::dTV(const float* f, int N, float epsilon) 
{
    int size = N * N;
    float* v = (float*)calloc(size, sizeof(float)); // zero init

    for (int s = 1; s < N - 1; ++s) {
        for (int t = 1; t < N - 1; ++t) {
            int idx = s * N + t;
            float f_st = f[idx];

            int up = (s - 1) * N + t;
            int left = s * N + (t - 1);
            int down = (s + 1) * N + t;
            int right = s * N + (t + 1);
            int down_left = (s + 1) * N + (t - 1);
            int up_right = (s - 1) * N + (t + 1);

            float term1_num = 2 * (f_st - f[up]) + 2 * (f_st - f[left]);
            float term1_den = sqrtf(epsilon + (f_st - f[up]) * (f_st - f[up]) + (f_st - f[left]) * (f_st - f[left]));

            float term2_num = 2 * (f[down] - f_st);
            float term2_den = sqrtf(epsilon + (f[down] - f_st) * (f[down] - f_st) + (f[down] - f[down_left]) * (f[down] - f[down_left]));

            float term3_num = 2 * (f[right] - f_st);
            float term3_den = sqrtf(epsilon + (f[right] - f_st) * (f[right] - f_st) + (f[right] - f[up_right]) * (f[right] - f[up_right]));

            v[idx] = term1_num / term1_den - term2_num / term2_den - term3_num / term3_den;
        }
    }

    return v;
}


// Helper function to convert degrees to radians
inline float deg2rad(float deg) {
    return deg * M_PI / 180.0;
}

static float* g_t_arr = nullptr;

// Comparator for qsort sorting indices by values in g_t_arr
int compare_indices(const void* a, const void* b) {
    size_t i1 = *(const size_t*)a;
    size_t i2 = *(const size_t*)b;
    float v1 = g_t_arr[i1];
    float v2 = g_t_arr[i2];
    if (v1 < v2) return -1;
    else if (v1 > v2) return 1;
    else return 0;
}

// Generate system matrix A (dense) for given parameters
float* GenSystemMatrix(
    int N,                       // image size (N x N)
    const float* theta,  // angles in degrees
    int bins,                    // number of rays per projection
    float width,
    int num_angles)                 // physical width of image
{
    int num_projections = num_angles;
    int total_rows = bins * num_projections;
    int total_cols = N * N;

    // Allocate flat system matrix (row-major order), zero-initialized
    float* A = (float*)calloc(total_rows * total_cols, sizeof(float));
    
    // Allocate and initialize x0 (bins length)
    float* x0 = (float*)malloc(bins * sizeof(float));
    float dx = width / (bins - 1);
    for (int i = 0; i < bins; ++i) {
        x0[i] = -width / 2.0f + i * dx;
    }

    // Allocate and initialize y0 (bins length) all zeros
    float* y0 = (float*)calloc(bins, sizeof(float));

    // Allocate and initialize coords (2*N+1 length)
    int coords_len = 2 * N + 1;
    float* coords = (float*)malloc(coords_len * sizeof(float));
    for (int i = 0; i < coords_len; ++i) {
        coords[i] = -N / 2.0f + i;
    }

    // Temporary arrays used inside loops
    float* x0theta = (float*)malloc(bins * sizeof(float));
    float* y0theta = (float*)malloc(bins * sizeof(float));

    float* tx = (float*)malloc(coords_len * sizeof(float));
    float* yx = (float*)malloc(coords_len * sizeof(float));

    float* ty = (float*)malloc(coords_len * sizeof(float));
    float* xy = (float*)malloc(coords_len * sizeof(float));

    // t, xxy, yxy combined arrays of size 2*coords_len
    int t_len = 2 * coords_len;
    float* t = (float*)malloc(t_len * sizeof(float));
    float* xxy = (float*)malloc(t_len * sizeof(float));
    float* yxy = (float*)malloc(t_len * sizeof(float));

    // Index array for sorting
    size_t* indices = (size_t*)malloc(t_len * sizeof(size_t));

    // Temporary arrays for sorting results
    float* xxy_sorted = (float*)malloc(t_len * sizeof(float));
    float* yxy_sorted = (float*)malloc(t_len * sizeof(float));

    // x_filtered, y_filtered maximum size = t_len
    float* x_filtered = (float*)malloc(t_len * sizeof(float));
    float* y_filtered = (float*)malloc(t_len * sizeof(float));
    int filtered_count;

    // x_unique, y_unique max size = t_len
    float* x_unique = (float*)malloc(t_len * sizeof(float));
    float* y_unique = (float*)malloc(t_len * sizeof(float));
    int unique_count;

    // aval array max size = t_len
    float* aval = (float*)malloc(t_len * sizeof(float));

    for (int proj_num = 0; proj_num < num_projections; ++proj_num) {
        float angle_deg = theta[proj_num];
        float angle_rad = deg2rad(angle_deg);
        float cos_theta = std::cos(angle_rad);
        float sin_theta = std::sin(angle_rad);

        for (int b = 0; b < bins; ++b) {
            x0theta[b] = cos_theta * x0[b] - sin_theta * y0[b];
            y0theta[b] = sin_theta * x0[b] + cos_theta * y0[b];
        }

        float a = -sin_theta;
        float bdir = cos_theta;

        for (int bin_num = 0; bin_num < bins; ++bin_num) {
            // compute tx, yx
            for (int k = 0; k < coords_len; ++k) {
                tx[k] = (coords[k] - x0theta[bin_num]) / a;
                yx[k] = bdir * tx[k] + y0theta[bin_num];
            }
            // compute ty, xy
            for (int k = 0; k < coords_len; ++k) {
                ty[k] = (coords[k] - y0theta[bin_num]) / bdir;
                xy[k] = a * ty[k] + x0theta[bin_num];
            }
            // combine
            for (int k = 0; k < coords_len; ++k) {
                t[k] = tx[k];
                xxy[k] = coords[k];
                yxy[k] = yx[k];

                t[k + coords_len] = ty[k];
                xxy[k + coords_len] = xy[k];
                yxy[k + coords_len] = coords[k];
            }

            // initialize indices
            for (int i = 0; i < t_len; ++i) {
                indices[i] = i;
            }
            // sort indices by t values 
            g_t_arr = t;
            qsort(indices, t_len, sizeof(size_t), compare_indices);
            g_t_arr = nullptr;
            
            // reorder xxy and yxy based on sorted indices
            for (int i = 0; i < t_len; ++i) {
                xxy_sorted[i] = xxy[indices[i]];
                yxy_sorted[i] = yxy[indices[i]];
            }

            // filter points inside box [-N/2, N/2]
            filtered_count = 0;
            for (int i = 0; i < t_len; ++i) {
                if (xxy_sorted[i] >= -N / 2.0f && xxy_sorted[i] <= N / 2.0f &&
                    yxy_sorted[i] >= -N / 2.0f && yxy_sorted[i] <= N / 2.0f) {
                    x_filtered[filtered_count] = xxy_sorted[i];
                    y_filtered[filtered_count] = yxy_sorted[i];
                    filtered_count++;
                }
            }

            // remove consecutive duplicates
            unique_count = 0;
            if (filtered_count > 0) {
                x_unique[unique_count] = x_filtered[0];
                y_unique[unique_count] = y_filtered[0];
                unique_count = 1;
                for (int i = 1; i < filtered_count; ++i) {
                    if (std::abs(x_filtered[i] - x_filtered[i - 1]) > 1e-10f ||
                        std::abs(y_filtered[i] - y_filtered[i - 1]) > 1e-10f) {
                        x_unique[unique_count] = x_filtered[i];
                        y_unique[unique_count] = y_filtered[i];
                        unique_count++;
                    }
                }
            }

            int num_segments = unique_count > 0 ? unique_count - 1 : 0;
            if (num_segments == 0) continue;

            for (int i = 0; i < num_segments; ++i) {
                float dxs = x_unique[i + 1] - x_unique[i];
                float dys = y_unique[i + 1] - y_unique[i];
                aval[i] = std::sqrt(dxs * dxs + dys * dys);
            }

            if ((bdir == 0.0f && std::abs(y0theta[bin_num] - N / 2.0f) < 1e-15f) ||
                (a == 0.0f && std::abs(x0theta[bin_num] - N / 2.0f) < 1e-15f)) {
                continue;
            }

            for (int i = 0; i < num_segments; ++i) {
                float xm = 0.5f * (x_unique[i] + x_unique[i + 1]) + N / 2.0f;
                float ym = 0.5f * (y_unique[i] + y_unique[i + 1]) + N / 2.0f;

                int col_x = (int)std::floor(xm);
                int col_y = (int)std::floor(ym);

                if (col_x >= 0 && col_x < N && col_y >= 0 && col_y < N) {
                    int col = col_y * N + col_x;
                    int row = proj_num * bins + bin_num;
                    A[row * total_cols + col] += aval[i];
                }
            }
        }
    }

    // free temporary arrays
    free(x0);
    free(y0);
    free(coords);
    free(x0theta);
    free(y0theta);
    free(tx);
    free(yx);
    free(ty);
    free(xy);
    free(t);
    free(xxy);
    free(yxy);
    free(indices);
    free(xxy_sorted);
    free(yxy_sorted);
    free(x_filtered);
    free(y_filtered);
    free(x_unique);
    free(y_unique);
    free(aval);

    return A; 
}


void ART::reconstruct_cudav1(const ProblemSetup& problem, const PM_ARTTV& pm, float* recon_h) {
    //intialize and allocate device recon
    Timer timer;
    float* recon_d;
    float* prev_recon_d;
    
    int N = problem.N;
    int num_projections = problem.bins * problem.num_angles;
    assert(num_projections==pm.NData);
    int total_pixels = N * N;
    cudaMalloc((void**)&recon_d, sizeof(float) * total_pixels);
    cudaMalloc((void**)&prev_recon_d, sizeof(float) * total_pixels);
    //copy initial state onto device
    cudaMemcpy(recon_d, pm.initial_h, sizeof(float) * total_pixels, cudaMemcpyHostToDevice);
    
    int blockSize = 256;
    int gridSize = (total_pixels + blockSize-1)/blockSize;

    float dot_h; float dotsq_h;
    float *dot_d; float *dotsq_d;
    cudaMalloc((void**)&dot_d, sizeof(float));
    cudaMalloc((void**)&dotsq_d, sizeof(float));

    int proj_idx;
    float scale;
    float zero = 0.0f;

    // float* prev_reconstruction_h = (float*)calloc(total_pixels, sizeof(float));

    for(int iter = 0; iter < pm.Iterations; ++iter){
        // cudaMemcpy(prev_reconstruction_h,recon_d,total_pixels*sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(prev_recon_d,recon_d,total_pixels*sizeof(float), cudaMemcpyDeviceToDevice);
        //ART step
        startTime(&timer);
        for(int m = 0; m < num_projections; ++m){
            proj_idx = problem.proj_order_h[m];
            assert(proj_idx<pm.NData);
            //zero out dot product, norm
            cudaMemcpy(dot_d,   &zero, sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dotsq_d, &zero, sizeof(float), cudaMemcpyHostToDevice);
            //call cuda kernel1: compute partial sum and partial sum-squared
            ARTStep1_d<<<gridSize, blockSize, 2 * blockSize * sizeof(float)>>>(
                problem.A_d, recon_d,
                dot_d,  dotsq_d,
                proj_idx,  total_pixels);
            cudaDeviceSynchronize();
            cudaMemcpy(&dot_h, dot_d, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&dotsq_h, dotsq_d, sizeof(float), cudaMemcpyDeviceToHost);
            if(dotsq_h>0){
                
                scale = (problem.projections_h[proj_idx] - dot_h) / dotsq_h;
                ARTStep2_d<<<gridSize, blockSize>>>(recon_d, problem.A_d, proj_idx, scale, total_pixels);  
            }
            cudaDeviceSynchronize(); 
        }
        stopTime(&timer);
        // TV regularization, back propagation step
        // Positivity step
        if (iter == 0) printf("ART Iteration done with %i steps: %f s\n", pm.NData, elapsedTime(timer));
        positivity<<<gridSize, blockSize>>>(recon_d, total_pixels);
        cudaDeviceSynchronize();
        cudaMemcpy(recon_h, recon_d, total_pixels * sizeof(float), cudaMemcpyDeviceToHost);

        float curr_dist = computeCurrDistCUDA(recon_d, prev_recon_d, problem.N * problem.N);

        //-----------
        if (curr_dist < pm.exit_error) {
            printf("Exit Condition Met, Iteration %d \n", iter + 1);
            break; // early exit
        }
        // GradientDescent::gradientDescentStep(recon_h, problem.N, pm.epsilon, pm.alpha, diff_norm, pm.GradDescSteps);
        startTime(&timer);
        gradientDescentStep_cudav1(recon_d, problem.N, pm.epsilon, pm.alpha, curr_dist*sqrtf((float)total_pixels), pm.GradDescSteps);
        // cudaMemcpy(recon_d, recon_h, total_pixels * sizeof(float), cudaMemcpyHostToDevice);
        stopTime(&timer);
        if (iter == 0) printf("Gradient Descent done with %i iterations: %f s\n", pm.GradDescSteps,elapsedTime(timer));
    }
    cudaDeviceSynchronize();
    cudaMemcpy(recon_h, recon_d, sizeof(float)*problem.N*problem.N, cudaMemcpyDeviceToHost);

    cudaFree(dot_d);
    cudaFree(dotsq_d);
    cudaFree(recon_d);
    cudaFree(prev_recon_d);

}


__global__ void ARTStep1_d(
    const float* A,        // M x N matrix in row-major layout
    const float* A2,       // length N vector
    float* dotOut,         // device scalar (single float) for dot product result
    float* dotsqOut,       // device scalar (single float) for sum-of-squares result
    int R,                 // row index in A (0 <= R < M)
    int total_pixels                  // number of columns (length of A2)
) {
    extern __shared__ float cache[];        // sized by launch: 2 * blockDim.x * sizeof(float)
    float* cacheDot = cache;                // [0 .. blockDim.x-1]
    float* cacheSq  = cache + blockDim.x;   // [blockDim.x .. 2*blockDim.x-1]

    int cacheIndex = threadIdx.x;
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    float tempDot = 0.0f;
    float tempSq  = 0.0f;

    // grid-stride loop over the row elements
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < total_pixels; i += stride) {
        float valA  = A[R * total_pixels + i];   // row-major indexing; stride==N in your case
        float valA2 = A2[i];
        tempDot += valA * valA2;
        tempSq  += valA * valA;
    }

    // store per-thread partials in shared memory
    cacheDot[cacheIndex] = tempDot;
    cacheSq[cacheIndex]  = tempSq;
    __syncthreads();

    // in-block reduction (binary tree)
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (cacheIndex < s) {
            cacheDot[cacheIndex] += cacheDot[cacheIndex + s];
            cacheSq[cacheIndex]  += cacheSq[cacheIndex + s];
        }
        __syncthreads();
    }

    // thread 0 of each block atomically adds the block result to global scalars
    if (cacheIndex == 0) {
        atomicAdd(dotOut,   cacheDot[0]);
        atomicAdd(dotsqOut, cacheSq[0]);
    }
}

__global__ void ARTStep2_d(
    float* R,          // device vector length N
    const float* A,    // device matrix M x N (row-major)
    int i,             // row index of A to add
    float scale,       // scaling factor
    int total_pixels              // length of vector R and number of columns in A
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_pixels) {
        R[idx] += scale * A[i * total_pixels + idx];
    }
}

__global__ void positivity(float* data, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        if (data[idx] < 0.0f) data[idx] = 0.0f;
    }
}


void gradientDescentStep_cudav1(float* recon_d, int N, float epsilon, float alpha, float grad_desc_size, int steps) {
    int size = N * N;
    int blockSize = 256;
    int gridSize = (size + blockSize - 1) / blockSize;

    // Allocate device memory for v and partial sums (for norm calculation)
    float* v_d = nullptr;
    cudaError_t err = cudaMalloc((void**)&v_d, size * sizeof(float));
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc v_d failed: " << cudaGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE);
    }

    int partialSumBlocks = gridSize;
    float* partialSums_d = nullptr;
    err = cudaMalloc((void**)&partialSums_d, partialSumBlocks * sizeof(float));
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc partialSums_d failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(v_d);
        exit(EXIT_FAILURE);
    }

    for (int step = 0; step < steps; ++step) {
        // Compute dTV vector v
        dTV_kernel<<<gridSize, blockSize>>>(recon_d, v_d, N, epsilon);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "dTV_kernel launch failed: " << cudaGetErrorString(err) << std::endl;
            break;
        }

        cudaDeviceSynchronize();

        // Compute sum of squares of v for normalization
        sumSquaresKernel<<<partialSumBlocks, blockSize, blockSize * sizeof(float)>>>(v_d, partialSums_d, size);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "sumSquaresKernel launch failed: " << cudaGetErrorString(err) << std::endl;
            break;
        }

        cudaDeviceSynchronize();

        // Copy partial sums to host and sum on host to get norm_v
        float* partialSums_h = new float[partialSumBlocks];
        cudaMemcpy(partialSums_h, partialSums_d, partialSumBlocks * sizeof(float), cudaMemcpyDeviceToHost);

        float norm_v = 0.0f;
        for (int i = 0; i < partialSumBlocks; ++i) {
            norm_v += partialSums_h[i];
        }
        delete[] partialSums_h;

        norm_v = sqrtf(norm_v);

        // Normalize v
        normalizeKernel<<<gridSize, blockSize>>>(v_d, norm_v, size);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "normalizeKernel launch failed: " << cudaGetErrorString(err) << std::endl;
            break;
        }

        cudaDeviceSynchronize();

        // Update reconstruction vector
        updateReconKernel<<<gridSize, blockSize>>>(recon_d, v_d, alpha, grad_desc_size, size);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "updateReconKernel launch failed: " << cudaGetErrorString(err) << std::endl;
            break;
        }

        cudaDeviceSynchronize();
    }

    // Free device memory
    cudaFree(v_d);
    cudaFree(partialSums_d);
}



__global__ void dTV_kernel(const float* f, float* v, int N, float epsilon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    int s = idx / N;
    int t = idx % N;

    // Only compute interior pixels (1..N-2)
    if (s > 0 && s < N - 1 && t > 0 && t < N - 1) {
        int up = (s - 1) * N + t;
        int left = s * N + (t - 1);
        int down = (s + 1) * N + t;
        int right = s * N + (t + 1);
        int down_left = (s + 1) * N + (t - 1);
        int up_right = (s - 1) * N + (t + 1);

        float f_st = f[idx];

        float term1_num = 2.0f * (f_st - f[up]) + 2.0f * (f_st - f[left]);
        float term1_den = sqrtf(epsilon + (f_st - f[up]) * (f_st - f[up]) + (f_st - f[left]) * (f_st - f[left]));

        float term2_num = 2.0f * (f[down] - f_st);
        float term2_den = sqrtf(epsilon + (f[down] - f_st) * (f[down] - f_st) + (f[down] - f[down_left]) * (f[down] - f[down_left]));

        float term3_num = 2.0f * (f[right] - f_st);
        float term3_den = sqrtf(epsilon + (f[right] - f_st) * (f[right] - f_st) + (f[right] - f[up_right]) * (f[right] - f[up_right]));

        v[idx] = term1_num / term1_den - term2_num / term2_den - term3_num / term3_den;
    }
    else {
        v[idx] = 0.0f;  // Boundary pixels zero gradient
    }
}

// Kernel to compute sum of squares for normalization (parallel reduction)
__global__ void sumSquaresKernel(const float* v, float* partialSums, int size) {
    extern __shared__ float sharedMem[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    float val = (idx < size) ? v[idx] * v[idx] : 0.0f;
    sharedMem[tid] = val;
    __syncthreads();

    // Parallel reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedMem[tid] += sharedMem[tid + s];
        }
        __syncthreads();
    }

    // Write block result to global memory
    if (tid == 0) partialSums[blockIdx.x] = sharedMem[0];
}

// Kernel to normalize vector v by norm_v
__global__ void normalizeKernel(float* v, float norm_v, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size && norm_v > 0.0f) {
        v[idx] /= norm_v;
    }
}

// Kernel to update reconstruction: recon = recon - alpha * grad_desc_size * v
__global__ void updateReconKernel(float* recon, const float* v, float alpha, float grad_desc_size, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        recon[idx] -= alpha * grad_desc_size * v[idx];
    }
}







__global__ void computeSquaredDiffSum(const float* recon, const float* prev_recon, 
                                      float* partial_sums, int total_pixels) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (idx < total_pixels) {
        float d = recon[idx] - prev_recon[idx];
        sum = d * d;
    }

    // Reduce within block
    sdata[tid] = sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write block result to global
    if (tid == 0) {
        partial_sums[blockIdx.x] = sdata[0];
    }
}

float computeCurrDistCUDA(const float* recon_d, const float* prev_recon_d, int total_pixels) {
    int blockSize = 256;
    int gridSize = (total_pixels + blockSize - 1) / blockSize;

    // Allocate space for partial sums
    float* partial_sums_d;
    cudaMalloc(&partial_sums_d, gridSize * sizeof(float));

    // Launch kernel
    computeSquaredDiffSum<<<gridSize, blockSize, blockSize * sizeof(float)>>>(
        recon_d, prev_recon_d, partial_sums_d, total_pixels
    );

    // Reduce partial sums on host
    float* partial_sums_h = new float[gridSize];
    cudaMemcpy(partial_sums_h, partial_sums_d, gridSize * sizeof(float), cudaMemcpyDeviceToHost);

    float diff_norm_sq = 0.0f;
    for (int i = 0; i < gridSize; ++i) {
        diff_norm_sq += partial_sums_h[i];
    }

    delete[] partial_sums_h;
    cudaFree(partial_sums_d);

    float diff_norm = sqrtf(diff_norm_sq);
    return diff_norm / sqrtf((float)total_pixels);
}