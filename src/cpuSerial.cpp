#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

struct SWResult{
    std::vector<int> matrix;
    int rows;
    int cols;
    int maxScore;
};

SWResult smithWatermanSerial(const std::string& seq1, const std::string& seq2, int matchScore = 2, int mismatchPenalty = -1, int gapPenalty = 1) {
    const int rows = static_cast<int>(seq1.size()) + 1;
    const int cols = static_cast<int>(seq2.size()) + 1;

    // Alignment score matrix represented linearly
    std::vector<int> H(rows * cols, 0);

    // Lambda function for mapping 2D coordinates to 1D row-major order
    auto idx = [cols](int r, int c) {return r * cols + c;};

    int maxScore = 0;

    for (int i = 1; i < rows; i++) {
        for (int j = 1; j < cols; j++) {
            int diag = H[idx(i - 1, j - 1)] + ((seq1[i - 1] == seq2[j - 1]) ? matchScore : mismatchPenalty);

            int up = H[idx(i - 1, j)] - gapPenalty;

            int left = H[idx(i, j - 1)] - gapPenalty;

            int score = std::max({0, diag, up, left});

            H[idx(i, j)] = score;

            if (score > maxScore)
                maxScore = score;
        }
    }

    return {std::move(H), rows, cols, maxScore};
}

bool compareMatrices(const std::vector<int>& reference, const std::vector<int>& candidate) {
    // Function for verifying correctness of alignment score matrices
    if (reference.size() != candidate.size())
        return false;

    for (size_t i = 0; i < reference.size(); i++) {
        if (reference[i] != candidate[i]) {
            std::cerr << "Mismatch at index " << i << ": ref=" << reference[i] << " candidate=" << candidate[i] << '\n';
            return false;
        }
    }

    return true;
}

int main() {
    std::string seq1 = "ACACACTA";
    std::string seq2 = "AGCACACA";

    auto result = smithWatermanSerial(seq1, seq2);

    std::cout << "Maximum score: " << result.maxScore << '\n';

    return 0;
}