#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <cstdlib>
#include <cuda_runtime.h>

#include "cpuSerial.cpp"

//cuda error check
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at "         \
                << __FILE__ << ":" << __LINE__ << std::endl;                   \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)


  //the big one
  __global__ void smithWatersonKernel(const char *d_data1, const char *d_data2, int length, int* d_matrix, int diagonal){
    //hello mr. gpt

    // Identify which thread this is on the current diagonal
    int thread = blockIdx.x * blockDim.x + threadIdx.x;

    // Calculate how many cells are on this diagonal
    int cells;

    if (diagonal <= length) {
        cells = diagonal;
    }
    else {
        cells = 2 * length - diagonal;
    }

    if (thread >= cells) {
        return;
    }

    // Determine the row and column for this thread
    int row;
    int col;

    if (diagonal <= length) {
        row = thread + 1;
        col = diagonal - thread;
    }
    else {
        row = diagonal - length + thread + 1;
        col = length - thread;
    }

    // Matrix width includes the zero boundary column
    int width = length + 1;

    // Get neighboring cells
    int top = d_matrix[(row - 1) * width + col];
    int left = d_matrix[row * width + (col - 1)];
    int diagonalValue = d_matrix[(row - 1) * width + (col - 1)];

    // Match or mismatch score
    int substitution = (d_data1[row - 1] == d_data2[col - 1]) ? 2 : -1;

    // Smith-Waterman recurrence
    int score = diagonalValue + substitution;

    if (top - 1 > score) {
        score = top - 1;
    }

    if (left - 1 > score) {
        score = left - 1;
    }

    if (score < 0) {
        score = 0;
    }

    // Write the calculated score
    d_matrix[row * width + col] = score;
}
//end of the big one


//file read function to put in vector
  std::vector<char> readFileToVector(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()){
        std::cerr <<"oh no"<< filename << std::endl;
        exit(1);
    }

    std::vector<char> data;
    char value;
    while(file >> value) {
        data.push_back(value);
    }
    return data;
  }


  int main(int argc, char *argv[]) {

    //get the files could be made more convenient later
                // std::cout << "starting read file to vector"<<std::endl;

    std::vector<char> h_data1 = readFileToVector("input_files/10000a.txt");
                // std::cout << "done with file A"<<std::endl;
    std::vector<char> h_data2 = readFileToVector("input_files/10000b.txt");
                // std::cout << "done with file B"<<std::endl;

    size_t bytes1 = h_data1.size() * sizeof(char);
    size_t bytes2 = h_data2.size() * sizeof(char);

    int length = h_data1.size();

    //check for cuda devices
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "Error: No CUDA-capable devices found." << std::endl;
        return EXIT_FAILURE;
    }

                //std::cout << "yup theres a gpu"<<std::endl;

    //cuda device allocation
    char *d_data1 = nullptr;
    char *d_data2 = nullptr;
    int* d_matrix = nullptr;

    //size_t matrixBytes = ((length+1) * (length+1)) * sizeof(int);
    size_t matrixBytes = (size_t)(length + 1) * (length + 1) * sizeof(int);
    
    auto memCpyStart1 = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaMalloc(&d_data1, bytes1));
                // std::cout << "cudaMalloc for file A done"<<std::endl;
    CUDA_CHECK(cudaMalloc(&d_data2, bytes2));
                // std::cout << "cudaMalloc for file B done"<<std::endl;
    CUDA_CHECK(cudaMalloc(&d_matrix, matrixBytes));
                // std::cout << "cudaMalloc for matrix done"<<std::endl;
    CUDA_CHECK(cudaMemset(d_matrix, 0, matrixBytes));
                // std::cout << "set all cells = to 0"<<std::endl;
    CUDA_CHECK(cudaMemcpy(d_data1, h_data1.data(), bytes1, cudaMemcpyHostToDevice));
                // std::cout << "cudaMemcpy for file A done"<<std::endl;

    CUDA_CHECK(cudaMemcpy(d_data2, h_data2.data(), bytes2, cudaMemcpyHostToDevice));
                // std::cout << "cudaMemcpy for file B done"<<std::endl;

    auto memCpyEnd1 = std::chrono::high_resolution_clock::now();

    //launch kernel?? timer should start
    auto start = std::chrono::high_resolution_clock::now();

/*
    //threads blocks for the kernel launching and what have you
    dim3 threadsPerBlock(16,16);
    dim3 blocksPerGrid (((length+16) /16),((length+16) /16));

    //launching the anti diagonal kernel
    smithWatersonKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_data1,
        d_data2,
        length,
        d_matrix,
        diagonal
    );
*/
int threadsPerBlock = 256;

// Launch one kernel for each anti-diagonal
for (int diagonal = 1; diagonal <= 2 * length - 1; diagonal++) {

    int cells;

    if (diagonal <= length) {
        cells = diagonal;
    }
    else {
        cells = 2 * length - diagonal;
    }

    int blocksPerGrid = (cells + threadsPerBlock - 1) / threadsPerBlock;

    smithWatersonKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_data1,
        d_data2,
        length,
        d_matrix,
        diagonal
    );

    CUDA_CHECK(cudaGetLastError());
}

    CUDA_CHECK(cudaDeviceSynchronize());

    //timer stop
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> elapsed = end - start;

    std::cout << "CUDA Kernel execution time: "
          << elapsed.count() << " ms" << std::endl;

    
    std::vector<int> h_matrix((length + 1) * (length + 1));

    auto memCpyStart2 = std::chrono::high_resolution_clock::now();

    //get the matrix off the gpu onto the host
    CUDA_CHECK(cudaMemcpy(
        h_matrix.data(),
        d_matrix,
        matrixBytes,
        cudaMemcpyDeviceToHost
    ));

    auto memCpyEnd2 = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> memCpyElapsed1 = memCpyEnd1 - memCpyStart1;
    std::chrono::duration<double, std::milli> memCpyElapsed2 = memCpyEnd2 - memCpyStart2;

    std::cout << "Total Memory Copy Time: " << memCpyElapsed1.count() + memCpyElapsed2.count() << " ms" << std::endl;

    std::cout << "Total Time: " << std::chrono::duration<double, std::milli>(end - start).count() + memCpyElapsed1.count() + memCpyElapsed2.count() << " ms" << std::endl;

    int rows = length;
    int columns = length;

    const int width = columns + 1;
    int maxScore = 0;
    for (int row = 1; row <= rows; ++row) {
        for (int column = 1; column <= columns; ++column) {
            maxScore = std::max(maxScore, h_matrix[row * width + column]);
        }
    }
    std::cout << "Maximum alignment score: " << maxScore << std::endl;

    // Convert h_data to std::string for CPU validation
    std::string str_data1(h_data1.begin(), h_data1.end());
    std::string str_data2(h_data2.begin(), h_data2.end());

    // Compare Validation with CPU implementation
    auto cpu_result = smithWatermanSerial(str_data1, str_data2);
    bool valid = compareMatrices(cpu_result.matrix, h_matrix);

    if (valid) {
        std::cout << "Validation successful: GPU and CPU results match." << std::endl;
    } else {
        std::cerr << "Validation failed: GPU and CPU results do not match." << std::endl;
    }

    //sadly have to free the memory );
    CUDA_CHECK(cudaFree(d_data1));
    CUDA_CHECK(cudaFree(d_data2));
    CUDA_CHECK(cudaFree(d_matrix));
  }
