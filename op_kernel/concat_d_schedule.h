#ifndef CONCAT_D_SCHEDULE_H
#define CONCAT_D_SCHEDULE_H

// Host-only, SDK-independent scheduling arithmetic, also exercised by portable tests.
#include <algorithm>
#include <limits>
#include <vector>
#include "concat_d_tiling_data.h"

namespace ConcatDPlan {
// CANN's operator code-generation compiler may use a pre-C++17 language mode.
// Both arguments are nonnegative scheduling sizes; Euclid needs no std::gcd.
inline int64_t Gcd(int64_t a, int64_t b)
{
    while (b != 0) {
        const int64_t remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}
inline bool Add(int64_t a, int64_t b, int64_t& out)
{
    if (a < 0 || b < 0 || a > std::numeric_limits<int64_t>::max() - b) return false;
    out = a + b;
    return true;
}
inline bool Mul(int64_t a, int64_t b, int64_t& out)
{
    if (a < 0 || b < 0 || (b != 0 && a > std::numeric_limits<int64_t>::max() / b)) return false;
    out = a * b;
    return true;
}
inline int64_t DivUp(int64_t a, int64_t b) { return a / b + (a % b != 0); }
inline bool AlignUp(int64_t a, int64_t unit, int64_t& out) { return Mul(DivUp(a, unit), unit, out); }

inline bool Build(const std::vector<int64_t>& sizes, int64_t rank, int64_t axis,
                  int64_t outer, int64_t inner, int64_t elemSize,
                  int64_t coreNum, int64_t ubSize, ConcatDTilingData& t)
{
    t = {};
    if (sizes.empty() || sizes.size() > std::numeric_limits<uint32_t>::max() ||
        rank < 1 || axis < 0 || axis >= rank || outer < 0 || inner < 0 || coreNum < 1 || ubSize < 2048 ||
        (elemSize != 1 && elemSize != 2 && elemSize != 4 && elemSize != 8)) return false;
    t.rank = rank;
    t.concatDim = axis;
    t.outer = outer;
    t.inner = inner;
    t.elemSize = elemSize;
    t.inputNum = static_cast<int64_t>(sizes.size());
    t.uniformSize = sizes[0];
    int64_t maxSize = 0;
    for (int64_t i = 0; i < t.inputNum; ++i) {
        if (sizes[i] != sizes[0]) t.uniformSize = -1;
        if (i < CONCATD_MAX_INPUT) {
            t.concatSizes[i] = sizes[i];
            t.prefixSizes[i] = t.concatLen;
        }
        if (!Add(t.concatLen, sizes[i], t.concatLen)) return false;
        maxSize = std::max(maxSize, sizes[i]);
    }
    int64_t sliceBytes;
    int64_t maxBlock;
    if (!Mul(inner, elemSize, sliceBytes) || !Mul(t.concatLen, sliceBytes, t.rowBytes) ||
        !Mul(outer, t.rowBytes, t.totalBytes) || !Mul(maxSize, sliceBytes, maxBlock)) return false;
    const int64_t budget = std::min<int64_t>(ubSize / (CONCATD_BUFFER_NUM * 2), 32768) / 32 * 32;
    t.ubBytes = std::max<int64_t>(32, std::min(budget, maxBlock / 32 * 32));
    if (t.totalBytes == 0) return true;

    int64_t unit = 32;
    if (inner == 1 && outer > 1 && t.inputNum > 1 && t.inputNum <= CONCATD_MAX_INPUT &&
        t.rowBytes <= 4096 && t.rowBytes <= budget && maxBlock < 32) {
        t.mode = 1;
        const int64_t paddedBlock = DivUp(maxBlock, 32) * 32;
        t.rowsPerTile = std::min<int64_t>({outer, budget / t.rowBytes, budget / paddedBlock, 4095});
        t.ubBytes = DivUp(t.rowsPerTile * std::max(t.rowBytes, paddedBlock), 32) * 32;
        unit = t.rowBytes / Gcd(t.rowBytes, int64_t{32}) * 32;
    }
    t.usedCores = std::min(coreNum, DivUp(t.totalBytes, 512));
    if (!AlignUp(DivUp(t.totalBytes, t.usedCores), unit, t.coreBytes)) return false;
    t.usedCores = DivUp(t.totalBytes, t.coreBytes);
    return t.usedCores >= 1 && t.usedCores <= coreNum;
}
} // namespace ConcatDPlan
#endif
