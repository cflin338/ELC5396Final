#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include <cmath>

//caluclating dTV
//  stensil implementation
template <int tileDim>
__global__ void dTV_tiled_kernel(const float * __restrict__ f,
                                 float * __restrict__ v,
                                 int n,
                                 float epsilon)
{
    //computing 
    // block origin (top-left pixel) in global coordinates (row, col)
    int block_row = blockIdx.y * tileDim;
    int block_col = blockIdx.x * tileDim;

    // thread coordinates inside block
    int ty = threadIdx.y; // row within block 0..tileDim-1
    int tx = threadIdx.x; // col within block 0..tileDim-1

    // shared memory array size (tileDim + 2)^2, using dynamic indexing
    __shared__ float sF[(/*tileDim+2*/ 34) * (/*tileDim+2*/ 34)]; 
    // Note: we choose an upper-bound size; ensure tileDim <= 32 for this declaration.
    const int S = tileDim + 2;

    // global coords of the element this thread cooperatively loads into shared memory
    // each thread will load up to a few locations to cover the shared tile; we do a small cooperative load pattern
    // shared memory coordinates start at (0,0) for global (block_row-1, block_col-1)
    int global_row_base = block_row - 1;
    int global_col_base = block_col - 1;

    // Cooperative loading: iterate over a small 2D loop to cover shared memory,
    // each thread loads multiple elements separated by blockDim.x/blockDim.y strides.
    for (int dy = ty; dy < S; dy += blockDim.y) {
        for (int dx = tx; dx < S; dx += blockDim.x) {
            int gr = global_row_base + dy;
            int gc = global_col_base + dx;
            float val = 0.0f;
            if (gr >= 0 && gr < n && gc >= 0 && gc < n) {
                val = f[gr * n + gc];
            } else {
                // outside image: you can choose to clamp, mirror, or zero-pad.
                // Here we zero-pad which is simple and safe.
                val = 0.0f;
            }
            sF[dy * S + dx] = val;
        }
    }
    __syncthreads();

    // compute coordinates of the pixel this thread will produce (one per thread)
    int out_row = block_row + ty;
    int out_col = block_col + tx;

    // only compute for interior pixels (skip boundaries 0 and n-1)
    if (out_row >= 1 && out_row < n - 1 && out_col >= 1 && out_col < n - 1) {
        // local shared memory coords of center pixel
        int ly = ty + 1;
        int lx = tx + 1;

        // read neighbors from shared memory
        float fst   = sF[ly * S + lx];
        float fsmt  = sF[(ly - 1) * S + lx];     // (s-1, t)
        float fstmt = sF[ly * S + (lx - 1)];     // (s, t-1)
        float fsp1t = sF[(ly + 1) * S + lx];     // (s+1, t)
        float fsp1tm1 = sF[(ly + 1) * S + (lx - 1)]; // (s+1, t-1)
        float fstp1 = sF[ly * S + (lx + 1)];     // (s, t+1)
        float fsmt1 = sF[(ly - 1) * S + (lx + 1)]; // (s-1, t+1)

        // compute the three denominators safely
        float a = fst - fsmt;
        float b = fst - fstmt;
        float denom1 = sqrtf(epsilon + a*a + b*b);

        float c = fsp1t - fst;
        float d = fsp1t - fsp1tm1;
        float denom2 = sqrtf(epsilon + c*c + d*d);

        float e = fstp1 - fst;
        float g = fstp1 - fsmt1;
        float denom3 = sqrtf(epsilon + e*e + g*g);

        float term1 = (2.0f * a + 2.0f * b) / denom1;
        float term2 = (2.0f * c) / denom2;
        float term3 = (2.0f * e) / denom3;

        v[out_row * n + out_col] = term1 - term2 - term3;
    } else if (out_row < n && out_col < n) {
        // boundary or outside: boundaries stay zero
        v[out_row * n + out_col] = 0.0f;
    }
    // done
}