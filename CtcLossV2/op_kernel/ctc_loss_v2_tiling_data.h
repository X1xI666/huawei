/* Runtime plan shared by host tiling and the Ascend C kernel. */
#ifndef CTC_LOSS_V2_TILING_DATA_H
#define CTC_LOSS_V2_TILING_DATA_H
#include <cstdint>
struct CtcLossV2TilingData {
    int64_t t = 0;
    int64_t n = 0;
    int64_t c = 0;
    int64_t s = 0;
    int64_t u = 0;
    int64_t up = 0;
    int64_t blank = 0;
    int64_t zeroInfinity = 0;
    int64_t indexIsInt64 = 0;
    int64_t samplesPerCore = 0;
    int64_t usedCores = 0;
    int64_t rowsPerFlush = 1;
    int64_t alphaSize = 0;
    int64_t baseStride = 0;
};
#endif
