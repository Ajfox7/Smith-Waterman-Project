#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <cuda_runtime.h>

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
  __global__ void smithWatersonKernel(const char *d_data1, const char *d_data2, int length, int* d_matrix){
    //take both of these arrays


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
    float value;
    while(file >> value) {
        data.push_back(value);
    }
    return data;
  }


  int main(int argc, char *argv[]) {

    //get the files could be made more convenient later
                std::cout << "starting read file to vector"<<std::endl;

    std::vector<char> h_data1 = readFileToVector("input_files/100a.txt");
                std::cout << "done with file A"<<std::endl;
    std::vector<char> h_data2 = readFileToVector("input_files/100b.txt");
                std::cout << "done with file B"<<std::endl;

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

                std::cout << "yup theres a gpu"<<std::endl;

    //cuda device allocation
    char *d_data1 = nullptr;
    char *d_data2 = nullptr;
    int* d_matrix = nullptr;

    size_t matrixBytes = ((length+1) * (length+1)) * sizeof(int);

    CUDA_CHECK(cudaMalloc(&d_data1, bytes1));
                std::cout << "cudaMalloc for file A done"<<std::endl;
    CUDA_CHECK(cudaMalloc(&d_data2, bytes2));
                std::cout << "cudaMalloc for file B done"<<std::endl;
    CUDA_CHECK(cudaMalloc(&d_matrix, matrixBytes));
                std::cout << "cudaMalloc for matrix done"<<std::endl;

    CUDA_CHECK(cudaMemcpy(d_data1, h_data1.data(), bytes1, cudaMemcpyHostToDevice));
                std::cout << "cudaMemcpy for file A done"<<std::endl;

    CUDA_CHECK(cudaMemcpy(d_data2, h_data2.data(), bytes2, cudaMemcpyHostToDevice));
                std::cout << "cudaMemcpy for file B done"<<std::endl;


    //launch kernel?? timer should start
    auto start = std::chrono::high_resolution_clock::now();

    //launching the kernel
    smithWatersonKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_data1,
        d_data2,
        length,
        d_matrix
    );

    
  }
