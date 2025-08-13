#include <stdlib.h>
#include <stdio.h>
#include <iostream>
#include <fstream>
#include "support.h"

void startTime(Timer* timer) {
    gettimeofday(&(timer->startTime), NULL);
}

void stopTime(Timer* timer) {
    gettimeofday(&(timer->endTime), NULL);
}

float elapsedTime(Timer timer) {
    return ((float) ((timer.endTime.tv_sec - timer.startTime.tv_sec) \
                + (timer.endTime.tv_usec - timer.startTime.tv_usec)/1.0e6));
}



void SaveReconToFile(const std::string& filename, int N, const float* recon) {
    std::ofstream out(filename);
    if (!out.is_open()) {
        std::cerr << "Error: Could not open file " << filename << " for writing.\n";
        return;
    }

    // First line: N
    out << N << "\n";

    // Output recon values
    int total_size = N * N;
    for (int i = 0; i < total_size; ++i) {
        out << recon[i];
        if ((i + 1) % N == 0)
            out << "\n";  // new row every N values (for readability)
        else
            out << " ";
    }

    out.close();
}