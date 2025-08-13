#pragma once
#include <vector>
#include <cmath>
#include <cassert>
#include "support.h"

struct ProblemSetup {
    // ---- Host-side storage ----
    float* A_h = nullptr;           // Host projection matrix (flattened)
    float* projections_h = nullptr; // Host projections array
    int* proj_order_h = nullptr;    // Host projection order
    float* truth_h = nullptr;  // Host truth image (flattened)
    float* angles_h = nullptr;      // Host angles array

    // ---- Device-side storage ----
    float* A_d = nullptr;           
    float* projections_d = nullptr;
    int* proj_order_d = nullptr;
    float* truth_d = nullptr;
    float* angles_d = nullptr;

    // ---- Problem parameters ----
    int N = 0;              // image dimension (N x N)
    int bins = 0;
    int min_angle = 0;
    int max_angle = 0;
    int angle_delta = 0;
    int num_angles = 0;
    float width = 0.0f;

    // ---- Memory management ----
    void allocateHostMemory() {
        size_t A_size = num_angles * bins * N * N;
        size_t proj_size = num_angles * bins;
        size_t truth_size = N * N;

        A_h = (float*)calloc(A_size, sizeof(float));
        projections_h = (float*)calloc(proj_size, sizeof(float));
        proj_order_h = (int*)malloc(proj_size * sizeof(int));
        truth_h = (float*)calloc(truth_size, sizeof(float));
        angles_h = (float*)malloc(num_angles * sizeof(float));
    }

    void allocateDeviceMemory() {
        size_t A_size = num_angles * bins * N * N * sizeof(float);
        size_t proj_size = num_angles * bins * sizeof(float);
        size_t truth_size = N * N * sizeof(float);
        size_t angles_size = num_angles * sizeof(float);

        cudaMalloc((void**)&A_d, A_size);
        cudaMalloc((void**)&projections_d, proj_size);
        cudaMalloc((void**)&proj_order_d, num_angles * bins * sizeof(int));
        cudaMalloc((void**)&truth_d, truth_size);
        cudaMalloc((void**)&angles_d, angles_size);
    }

    void copyHostToDevice() {
        size_t A_size = num_angles * bins * N * N * sizeof(float);
        size_t proj_size = num_angles * bins * sizeof(float);
        size_t truth_size = N * N * sizeof(float);
        size_t angles_size = num_angles * sizeof(float);

        cudaMemcpy(A_d, A_h, A_size, cudaMemcpyHostToDevice);
        cudaMemcpy(projections_d, projections_h, proj_size, cudaMemcpyHostToDevice);
        cudaMemcpy(proj_order_d, proj_order_h, num_angles * bins * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(truth_d, truth_h, truth_size, cudaMemcpyHostToDevice);
        cudaMemcpy(angles_d, angles_h, angles_size, cudaMemcpyHostToDevice);
    }

    void copyDeviceToHost() {
        size_t A_size = num_angles * bins * N * N * sizeof(float);
        size_t proj_size = num_angles * bins * sizeof(float);
        size_t truth_size = N * N * sizeof(float);
        size_t angles_size = num_angles * sizeof(float);

        cudaMemcpy(A_h, A_d, A_size, cudaMemcpyDeviceToHost);
        cudaMemcpy(projections_h, projections_d, proj_size, cudaMemcpyDeviceToHost);
        cudaMemcpy(proj_order_h, proj_order_d, num_angles * bins * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(truth_h, truth_d, truth_size, cudaMemcpyDeviceToHost);
        cudaMemcpy(angles_h, angles_d, angles_size, cudaMemcpyDeviceToHost);
    }

    void freeHostMemory() {
        free(A_h);
        free(projections_h);
        free(proj_order_h);
        free(truth_h);
        free(angles_h);
    }

    void freeDeviceMemory() {
        cudaFree(A_d);
        cudaFree(projections_d);
        cudaFree(proj_order_d);
        cudaFree(truth_d);
        cudaFree(angles_d);
    }
};

struct PM_ARTTV {
    // ---- Host-side storage ----
    float* initial_h;           
    // ---- Device-side storage ----
    float* initial_d;     
    // ---- Problem parameters ----
    int N = 0;              // image dimension (N x N)
    int Iterations;
    int NData;
    float exit_error;
    int GradDescSteps;
    float alpha;
    float epsilon;
    // ---- Memory management ----
    void allocateHostMemory() {
        size_t img_size = N * N;

        initial_h = (float*)calloc(img_size, sizeof(float));
    }

    void allocateDeviceMemory() {
        size_t img_size = N * N * sizeof(float);

        cudaMalloc((void**)&initial_d, img_size);
    }

    void copyHostToDevice() {
        size_t img_size = N * N * sizeof(float);

        cudaMemcpy(initial_d, initial_h, img_size, cudaMemcpyHostToDevice);
    }

    void copyDeviceToHost() {
        size_t img_size = N * N * sizeof(float);

        cudaMemcpy(initial_h, initial_d, img_size, cudaMemcpyDeviceToHost);
    }

    void freeHostMemory() {
        free(initial_h);
    }

    void freeDeviceMemory() {
        cudaFree(initial_d);
    }
};

class GradientDescent {
    public:
        // Computes gradient of TV cost function for image f (size N*N)
        // Returns a vector same size as f
        static float* dTV(const float* f, int N, float epsilon);

        // Performs TV gradient descent steps
        static void gradientDescentStep(float* recon, int N, float epsilon, float alpha, float grad_desc_size, int steps);
        
};

class ART {
public:
    static void reconstruct(const ProblemSetup& problem, const PM_ARTTV& pm, float* recon_out   );
    static void reconstruct_cudav1(const ProblemSetup& problem, const PM_ARTTV& pm, float* recon_out   );
};

float* GenSystemMatrix( int, const float*, int, float, int );

__global__ void ARTStep1_d(
    const float* ,        // M x N matrix in row-major layout
    const float* ,       // length N vector
    float* ,         // device scalar (single float) for dot product result
    float* ,       // device scalar (single float) for sum-of-squares result
    int ,                 // row index in A (0 <= R < M)
    int 
);
__global__ void  ARTStep2_d(float* ,          // device vector length N
    const float* ,    // device matrix M x N (row-major)
    int ,             // row index of A to add
    float ,       // scaling factor
    int  );
__global__ void positivity(float* , int );



__global__ void gradientDescentStepCUDA(float* , int , float ,
                                              float , float , int );
__global__ void updateReconKernel(float* , const float* , float , float , int );
__global__ void normalizeKernel(float* , float , int );
__global__ void norm_reduce_kernel(const float* , float* , int );
__global__ void dTV_kernel(const float* , float* , int , float );
void gradientDescentStep_cudav1(float* , int , float , float , float , int );
__global__ void sumSquaresKernel(const float* , float* , int );



__global__ void computeSquaredDiffSum(
    const float* recon,          // Current reconstruction (device)
    const float* prev_recon,     // Previous reconstruction (device)
    float* partial_sums,         // Output partial sums (device)
    int total_pixels             // Number of pixels
);

// Host function to compute normalized difference norm
float computeCurrDistCUDA(
    const float* recon_d,        // Current reconstruction (device)
    const float* prev_recon_d,   // Previous reconstruction (device)
    int total_pixels             // Number of pixels
);