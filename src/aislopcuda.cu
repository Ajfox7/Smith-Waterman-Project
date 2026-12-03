#include <algorithm>
#include <climits>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <chrono>

#include <cuda_runtime.h>

#include "cpuSerial.cpp"

namespace {

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)), "cudaMalloc");
    }

    ~DeviceBuffer() {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const {
        return data_;
    }

private:
    T* data_ = nullptr;
};

__global__ void computeDiagonal(
    const char* seq1,
    const char* seq2,
    int* matrix,
    int* maxScore,
    int cols,
    int diagonal,
    int firstRow,
    int cellCount,
    int matchScore,
    int mismatchPenalty,
    int gapPenalty) {
    const std::size_t offset =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (offset >= static_cast<std::size_t>(cellCount)) {
        return;
    }

    const int i = firstRow + static_cast<int>(offset);
    const int j = diagonal - i;
    const int index = i * cols + j;

    const int diagonalScore =
        matrix[(i - 1) * cols + j - 1] +
        ((seq1[i - 1] == seq2[j - 1]) ? matchScore : mismatchPenalty);
    const int upScore = matrix[(i - 1) * cols + j] - gapPenalty;
    const int leftScore = matrix[i * cols + j - 1] - gapPenalty;
    const int score = max(0, max(diagonalScore, max(upScore, leftScore)));

    matrix[index] = score;
    atomicMax(maxScore, score);
}

} // namespace

SWResult smithWatermanCuda(
    const std::string& seq1,
    const std::string& seq2,
    int matchScore = 2,
    int mismatchPenalty = -1,
    int gapPenalty = 1) {
    if (seq1.size() >= static_cast<std::size_t>(INT_MAX) ||
        seq2.size() >= static_cast<std::size_t>(INT_MAX)) {
        throw std::length_error("Sequence is too long for int-based matrix indexing");
    }

    const int rows = static_cast<int>(seq1.size()) + 1;
    const int cols = static_cast<int>(seq2.size()) + 1;
    const std::size_t matrixSize =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (matrixSize > static_cast<std::size_t>(INT_MAX)) {
        throw std::length_error("Score matrix is too large for int-based indexing");
    }

    std::vector<int> matrix(matrixSize, 0);
    if (rows == 1 || cols == 1) {
        return {std::move(matrix), rows, cols, 0};
    }

    DeviceBuffer<char> deviceSeq1(std::max<std::size_t>(seq1.size(), 1));
    DeviceBuffer<char> deviceSeq2(std::max<std::size_t>(seq2.size(), 1));
    DeviceBuffer<int> deviceMatrix(matrixSize);
    DeviceBuffer<int> deviceMaxScore(1);

    checkCuda(
        cudaMemcpy(deviceSeq1.get(), seq1.data(), seq1.size(), cudaMemcpyHostToDevice),
        "copy seq1 to device");
    checkCuda(
        cudaMemcpy(deviceSeq2.get(), seq2.data(), seq2.size(), cudaMemcpyHostToDevice),
        "copy seq2 to device");
    checkCuda(cudaMemset(deviceMatrix.get(), 0, matrixSize * sizeof(int)), "initialize matrix");
    checkCuda(cudaMemset(deviceMaxScore.get(), 0, sizeof(int)), "initialize maximum score");

    constexpr int threadsPerBlock = 256;
    const int lastDiagonal = (rows - 1) + (cols - 1);

    auto kernelStart = std::chrono::steady_clock::now();

    for (int diagonal = 2; diagonal <= lastDiagonal; ++diagonal) {
        const int firstRow = std::max(1, diagonal - (cols - 1));
        const int lastRow = std::min(rows - 1, diagonal - 1);
        const int cellCount = lastRow - firstRow + 1;
        const int blockCount = (cellCount - 1) / threadsPerBlock + 1;

        computeDiagonal<<<blockCount, threadsPerBlock>>>(
            deviceSeq1.get(),
            deviceSeq2.get(),
            deviceMatrix.get(),
            deviceMaxScore.get(),
            cols,
            diagonal,
            firstRow,
            cellCount,
            matchScore,
            mismatchPenalty,
            gapPenalty);
        checkCuda(cudaGetLastError(), "launch diagonal kernel");
    }

    auto kernelStop = std::chrono::steady_clock::now();
    double totalKernelTime = std::chrono::duration<double, std::milli>(kernelStop - kernelStart).count();
    std::cout << "time elapsed: " << totalKernelTime << " ms" << '\n';

    checkCuda(
        cudaMemcpy(matrix.data(), deviceMatrix.get(), matrixSize * sizeof(int), cudaMemcpyDeviceToHost),
        "copy score matrix from device");

    int maxScore = 0;
    checkCuda(
        cudaMemcpy(&maxScore, deviceMaxScore.get(), sizeof(int), cudaMemcpyDeviceToHost),
        "copy maximum score from device");

    return {std::move(matrix), rows, cols, maxScore};
}

int main() {
    const std::string seq1 = "ACACACTA";
    const std::string seq2 = "AGCACACA";

    const auto cpuResult = smithWatermanSerial(seq1, seq2);
    const auto cudaResult = smithWatermanCuda(seq1, seq2);
    const bool valid =
        cpuResult.matrix == cudaResult.matrix &&
        cpuResult.maxScore == cudaResult.maxScore;

    std::cout << "CUDA maximum score: " << cudaResult.maxScore
              << " Matrix matches serial: " << std::boolalpha << valid << '\n';
    return valid ? 0 : 1;
}