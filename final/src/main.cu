#include "ART.h"
#include <iostream>
#include <algorithm>
#include "support.h"


int main(int argc, char* argv[]) {
    // Initialize problem, pm here...
    ProblemSetup problem;
    PM_ARTTV pm;
    Timer timer;
    bool cuda_implementation;
    std::string output_filename;
    // N, bins, angles, min_angle, max_angle, angle_delta, output file name

    if(argc == 1) {
        problem.N = 64;
        problem.bins = 128;
        problem.min_angle = 0;
        problem.max_angle = 180;
        problem.angle_delta = 1;
        output_filename = "output.txt";
        pm.Iterations = 100;
        cuda_implementation=false;
    }
    else{
        problem.N = atoi(argv[1]);
        problem.bins = atoi(argv[2]);
        problem.min_angle = atoi(argv[3]);
        problem.max_angle = atoi(argv[4]);
        problem.angle_delta = atoi(argv[5]);
        pm.Iterations = atoi(argv[6]);
        cuda_implementation=(atoi(argv[7])==1);
        output_filename = argv[8];
    }

    int total_pixels = problem.N*problem.N;
    std::cout<<"Image size: "<< problem.N <<std::endl;
    std::cout<<"Max angle: " << problem.max_angle <<std::endl;
    std::cout<<"Max iterations: "<<pm.Iterations << std::endl;
    problem.width = std::round(std::sqrt(2)*problem.N)-1;
    problem.num_angles = int((problem.max_angle - problem.min_angle) / problem.angle_delta) + 1 ;

    // initializations for problem
    pm.N = problem.N;
    pm.NData = problem.bins * problem.num_angles;
    pm.exit_error = 1e-5;
    pm.GradDescSteps = 5;       //paper value
    pm.alpha = 0.2;             //paper value
    pm.epsilon = 1e-8;          //paper value
    
    //allocate host memory
    std::cout<<"Allocating"<<std::endl;
    startTime(&timer);
    problem.allocateHostMemory();
    pm.allocateHostMemory();
    stopTime(&timer); printf("Host memory allocation done: %f s\n", elapsedTime(timer));

    for(int ctr = 0; ctr < problem.num_angles; ++ctr){
        problem.angles_h[ctr] = problem.min_angle + problem.angle_delta*ctr;
    }

    std::cout<<"Generating A Matrix" << std::endl;
    startTime(&timer);
    problem.A_h = GenSystemMatrix(problem.N, problem.angles_h, problem.bins, problem.width, problem.num_angles);
    stopTime(&timer); printf("Time to generate A matrix: %f s\n", elapsedTime(timer));

    for (int y = 0; y < problem.N; ++y) {
        for (int x = 0; x < problem.N; ++x) {
            float dx = x - problem.N/2 + 0.5; // pixel-centered coordinates
            float dy = y - problem.N/2 + 0.5;
            if (std::sqrt(dx * dx + dy * dy) <= problem.N/4) {
                problem.truth_h[y * problem.N + x] = 1.0f;
            }
        }
    }
    
    std::cout<<"Creating projections"<<std::endl;
    //generating projections
    for (int i = 0; i < problem.bins*problem.num_angles; ++i) {
        //iterate through each row, performing a dot product between row and truth
        float sum = 0.0;
        for (int j = 0; j < total_pixels; ++j) {
            sum += problem.A_h[i * total_pixels + j] * problem.truth_h[j];
        }
        problem.projections_h[i] = sum;
    }

    std::cout<<"Setting Projection Order"<<std::endl;
    for(int i = 0; i<problem.bins*problem.num_angles; ++i){
        problem.proj_order_h[i] = i;
    }
    
    stopTime(&timer); printf("Initializations done: %f s\n", elapsedTime(timer));

    float* recon = (float*) malloc(total_pixels * sizeof(float));
    std::cout<<"Allocating Device Memory"<<std::endl;
    startTime(&timer);
    problem.allocateDeviceMemory();
    pm.allocateDeviceMemory();
    stopTime(&timer); printf("Device allocation done: %f s\n", elapsedTime(timer));
    cudaDeviceSynchronize();
    std::cout<<"transfering to device"<<std::endl;
    startTime(&timer);
    problem.copyHostToDevice();
    pm.copyHostToDevice();
    stopTime(&timer); printf("Device transfer done: %f s\n", elapsedTime(timer));
    cudaDeviceSynchronize();

    startTime(&timer);
    if(cuda_implementation){
        std::cout<<"CUDA IMPLEMENTATION"<<std::endl;
        ART::reconstruct_cudav1(problem, pm, recon);
    }
    else{
        std::cout<<"NAIVE IMPLEMENTATION"<<std::endl;
        ART::reconstruct(problem, pm, recon);
    }

    problem.copyDeviceToHost();
    problem.freeDeviceMemory();
    pm.copyDeviceToHost();
    pm.freeDeviceMemory();
    stopTime(&timer); printf("Reconstruction done: %f s\n", elapsedTime(timer));
    std::cout<<"\n";
    SaveReconToFile(output_filename, problem.N, recon);

    //free local memory
    free(recon);
    problem.freeHostMemory();
    pm.freeHostMemory();
    return 0;

}


