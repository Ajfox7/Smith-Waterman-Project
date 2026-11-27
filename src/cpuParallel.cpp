#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "cpuSerial.cpp"
#include <omp.h>

SWResult smithWatermanOpenMP(const std::string& seq1, const std::string& seq2, int matchScore = 2, int mismatchPenalty = -1, int gapPenalty = 1) {
    const int rows = static_cast<int>(seq1.size()) + 1;
    const int cols = static_cast<int>(seq2.size()) + 1;

    std::vector<int> H(rows * cols, 0);

    auto idx = [cols](int r, int c) {return r * cols + c;};

    int globalMax = 0;

#pragma omp parallel
{
        int localMax = 0;

        for (int diagonal = 2; diagonal <= rows + cols - 2; diagonal++) {
            int iStart = std::max(1, diagonal - (cols - 1));

            int iEnd = std::min(rows - 1, diagonal - 1);

#pragma omp for schedule(static)
            for (int i = iStart; i <= iEnd; i++) {
                int j = diagonal - i;

                int diag = H[idx(i - 1, j - 1)] + ((seq1[i - 1] == seq2[j - 1]) ? matchScore : mismatchPenalty);

                int up = H[idx(i - 1, j)] - gapPenalty;

                int left = H[idx(i, j - 1)] - gapPenalty;

                int score = std::max({0, diag, up, left});

                H[idx(i, j)] = score;

                localMax = std::max(localMax, score);
            }
        }

#pragma omp critical
        {
            globalMax = std::max(globalMax, localMax);
        }
    }

    return {std::move(H), rows, cols, globalMax};
}

int main() {
    std::string seq1 = "ACACACTA";
    std::string seq2 = "AGCACACA";

    auto result1 = smithWatermanSerial(seq1, seq2);
    auto result2 = smithWatermanOpenMP(seq1, seq2);

    bool valid = compareMatrices(result1.matrix, result2.matrix);

    std::cout << "Maximum score: " << result1.maxScore << " Valid: " << valid << '\n';

    return 0;
}