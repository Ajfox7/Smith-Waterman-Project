#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cstring>

#include "cpuSerial.cpp"

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at "         \
                << __FILE__ << ":" << __LINE__ << std::endl;                   \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

constexpr int TILE_SIZE = 32;

__global__ void initBoundaries(int rows, int columns, int *d_matrix) {
    // Initialize the first row and first column of the scoring matrix to 0
    const int width = columns + 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= columns) {
        d_matrix[idx] = 0;
    }
    if (idx <= rows) {
        d_matrix[idx * width] = 0;
    }
}

__global__ void smithWatermanTileWave(
    const char *d_data1,
    const char *d_data2,
    int rows,
    int columns,
    int *d_matrix,
    int tileDiagonal,
    int firstTileRow,
    int tileColumns
) {
    // Kernel to compute the Smith-Waterman scoring matrix using a tiled approach with wavefront parallelism
    __shared__ int tile[TILE_SIZE * TILE_SIZE];
    const int width = columns + 1;

    const int tileRow = firstTileRow + blockIdx.x;
    const int tileColumn = tileDiagonal - tileRow;
    if (tileColumn < 0 || tileColumn >= tileColumns) {
        return;
    }

    const int rowStart = tileRow * TILE_SIZE + 1;
    const int columnStart = tileColumn * TILE_SIZE + 1;
    const int tileHeight = min(TILE_SIZE, rows - tileRow * TILE_SIZE);
    const int tileWidth = min(TILE_SIZE, columns - tileColumn * TILE_SIZE);

    for (int diagonal = 0; diagonal < tileHeight + tileWidth - 1; ++diagonal) {
        const int firstRow = max(0, diagonal - (tileWidth - 1));
        const int lastRow = min(diagonal, tileHeight - 1);

        for (int offset = threadIdx.x;
             offset <= lastRow - firstRow;
             offset += blockDim.x) {
            const int localRow = firstRow + offset;
            const int localColumn = diagonal - localRow;
            const int row = rowStart + localRow;
            const int column = columnStart + localColumn;

            const int top = (localRow == 0)
                ? d_matrix[(row - 1) * width + column]
                : tile[(localRow - 1) * TILE_SIZE + localColumn];
            const int left = (localColumn == 0)
                ? d_matrix[row * width + column - 1]
                : tile[localRow * TILE_SIZE + localColumn - 1];
            const int diagonalValue = (localRow == 0 || localColumn == 0)
                ? d_matrix[(row - 1) * width + column - 1]
                : tile[(localRow - 1) * TILE_SIZE + localColumn - 1];

            const int substitution =
                (d_data1[row - 1] == d_data2[column - 1]) ? 2 : -1;
            const int score = max(
                0,
                max(diagonalValue + substitution,
                    max(top - 1, left - 1)));

            tile[localRow * TILE_SIZE + localColumn] = score;
            d_matrix[row * width + column] = score;
        }
        __syncthreads();
    }
}

std::vector<char> readFileToVector(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Unable to open " << filename << std::endl;
        std::exit(EXIT_FAILURE);
    }

    std::vector<char> data;
    char value;
    while (file >> value) {
        data.push_back(value);
    }
    return data;
}

int main() {
    cudaFree(0); // Initialize CUDA context

    std::vector<char> temp_data1 = readFileToVector("input_files/30000a.txt");
    std::vector<char> temp_data2 = readFileToVector("input_files/30000b.txt");

    if (temp_data1.size() > INT_MAX || temp_data2.size() > INT_MAX) {
        std::cerr << "Input sequences are too long." << std::endl;
        return EXIT_FAILURE;
    }

    const int rows = static_cast<int>(temp_data1.size());
    const int columns = static_cast<int>(temp_data2.size());
    const size_t bytes1 = temp_data1.size() * sizeof(char);
    const size_t bytes2 = temp_data2.size() * sizeof(char);
    const size_t matrixElements = (static_cast<size_t>(rows) + 1) * (static_cast<size_t>(columns) + 1);
    const size_t matrixBytes = matrixElements * sizeof(int);

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "Error: No CUDA-capable devices found." << std::endl;
        return EXIT_FAILURE;
    }

    // Declare device and pinned host pointers
    char *d_data1 = nullptr;
    char *d_data2 = nullptr;
    int *d_matrix = nullptr;

    // Declare pinned host pointers
    char *h_data1_pinned = nullptr;
    char *h_data2_pinned = nullptr;
    int *h_matrix_pinned = nullptr;

    // Allocate device memory
    CUDA_CHECK(cudaMalloc(&d_data1, bytes1));
    CUDA_CHECK(cudaMalloc(&d_data2, bytes2));
    CUDA_CHECK(cudaMalloc(&d_matrix, matrixBytes));

    // Allocate pinned host memory
    CUDA_CHECK(cudaMallocHost(&h_data1_pinned, bytes1));
    CUDA_CHECK(cudaMallocHost(&h_data2_pinned, bytes2));
    CUDA_CHECK(cudaMallocHost(&h_matrix_pinned, matrixBytes));

    // Copy sequence data into pinned host buffers (and release temporary vectors)
    std::memcpy(h_data1_pinned, temp_data1.data(), bytes1);
    std::memcpy(h_data2_pinned, temp_data2.data(), bytes2);
    temp_data1.clear();
    temp_data1.shrink_to_fit();
    temp_data2.clear();
    temp_data2.shrink_to_fit();

    // Benchmark Host-to-Device transfer using pinned buffers
    const auto memCpyStart1 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(d_data1, h_data1_pinned, bytes1, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_data2, h_data2_pinned, bytes2, cudaMemcpyHostToDevice));
    const auto memCpyEnd1 = std::chrono::high_resolution_clock::now();

    // Calculate the number of tiles in each dimension
    const int tileRows = (rows + TILE_SIZE - 1) / TILE_SIZE;
    const int tileColumns = (columns + TILE_SIZE - 1) / TILE_SIZE;
    const int initThreads = 256;
    const int initBlocks = (std::max(rows, columns) + initThreads) / initThreads;

    const auto start = std::chrono::high_resolution_clock::now();
    initBoundaries<<<initBlocks, initThreads>>>(rows, columns, d_matrix);
    CUDA_CHECK(cudaGetLastError());

    // Launch the tiled Smith-Waterman kernel using wavefront parallelism
    const int totalTileDiagonals = tileRows + tileColumns - 1;
    for (int tileDiagonal = 0; tileDiagonal < totalTileDiagonals; ++tileDiagonal) {
        const int firstTileRow = std::max(0, tileDiagonal - (tileColumns - 1));
        const int lastTileRow = std::min(tileDiagonal, tileRows - 1);
        const int numDiagonalTiles = lastTileRow - firstTileRow + 1;

        smithWatermanTileWave<<<numDiagonalTiles, TILE_SIZE>>>(
            d_data1, d_data2, rows, columns, d_matrix, tileDiagonal, firstTileRow, tileColumns
        );
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    const auto end = std::chrono::high_resolution_clock::now();
    std::cout << "CUDA kernel execution time: " 
              << std::chrono::duration<double, std::milli>(end - start).count() << " ms" << std::endl;

    // Benchmark Device-to-Host transfer using pinned matrix buffer
    auto memCpyStart2 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(h_matrix_pinned, d_matrix, matrixBytes, cudaMemcpyDeviceToHost));
    auto memCpyEnd2 = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> memCpyElapsed1 = memCpyEnd1 - memCpyStart1;
    std::chrono::duration<double, std::milli> memCpyElapsed2 = memCpyEnd2 - memCpyStart2;

    std::cout << "Total Memory Copy Time: " 
              << memCpyElapsed1.count() + memCpyElapsed2.count() << " ms" << std::endl;
    std::cout << "Total Time: " 
              << std::chrono::duration<double, std::milli>(end - start).count() + memCpyElapsed1.count() + memCpyElapsed2.count() 
              << " ms" << std::endl;

    const int width = columns + 1;
    int maxScore = 0;
    for (int row = 1; row <= rows; ++row) {
        for (int column = 1; column <= columns; ++column) {
            maxScore = std::max(maxScore, h_matrix_pinned[row * width + column]);
        }
    }
    std::cout << "Maximum alignment score: " << maxScore << std::endl;

    // Construct strings directly from the pinned buffers for CPU validation
    std::string str_data1(h_data1_pinned, bytes1);
    std::string str_data2(h_data2_pinned, bytes2);

    std::vector<int> h_matrix_vec(h_matrix_pinned, h_matrix_pinned + matrixElements);
    auto cpu_result = smithWatermanSerial(str_data1, str_data2);
    bool valid = compareMatrices(cpu_result.matrix, h_matrix_vec);

    if (valid) {
        std::cout << "Validation successful: GPU and CPU results match." << std::endl;
    } else {
        std::cerr << "Validation failed: GPU and CPU results do not match." << std::endl;
    }

    // Free all device and pinned host memory
    CUDA_CHECK(cudaFree(d_data1));
    CUDA_CHECK(cudaFree(d_data2));
    CUDA_CHECK(cudaFree(d_matrix));
    CUDA_CHECK(cudaFreeHost(h_data1_pinned));
    CUDA_CHECK(cudaFreeHost(h_data2_pinned));
    CUDA_CHECK(cudaFreeHost(h_matrix_pinned));

    return EXIT_SUCCESS;
}