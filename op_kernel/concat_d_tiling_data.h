#ifndef CONCAT_D_TILING_DATA_H
#define CONCAT_D_TILING_DATA_H
#include <cstdint>
constexpr int64_t CONCATD_MAX_INPUT = 128;
constexpr int64_t CONCATD_BUFFER_NUM = 2;

// Host, kernel and CPU fixtures share this fixed-width ABI.
struct ConcatDTilingData {
    int64_t rank = 0;
    int64_t concatDim = 0;
    int64_t outer = 0;
    int64_t inner = 0;
    int64_t inputNum = 0;
    int64_t elemSize = 0;
    int64_t concatLen = 0;
    int64_t totalBytes = 0;
    int64_t coreBytes = 0;
    int64_t ubBytes = 0;
    int64_t usedCores = 1;
    int64_t mode = 0; // 0: segments / memcpy; 1: batch fragmented last-axis rows in UB.
    int64_t rowBytes = 0;
    int64_t rowsPerTile = 0;
    int64_t uniformSize = -1; // Allows the pointer-only descriptor variant when all axis sizes agree.
    int64_t concatSizes[CONCATD_MAX_INPUT] = {};
    int64_t prefixSizes[CONCATD_MAX_INPUT] = {};
};
static_assert(sizeof(ConcatDTilingData) == (15 + 2 * CONCATD_MAX_INPUT) * sizeof(int64_t),
              "Unexpected tiling padding");
#endif
