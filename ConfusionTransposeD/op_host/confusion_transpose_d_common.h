#ifndef CONFUSION_TRANSPOSE_D_COMMON_H
#define CONFUSION_TRANSPOSE_D_COMMON_H

#include <cstdint>
#include <limits>
#include <vector>
#include "../op_kernel/confusion_transpose_d_tiling_data.h"

namespace ConfusionTransposeDHost {

inline bool Mul(int64_t a, int64_t b, int64_t& out)
{
    if (a < 0 || b < 0) return false;
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool Permutation(const std::vector<int64_t>& perm, int64_t rank)
{
    if (rank < 0 || perm.size() != static_cast<size_t>(rank) || rank > CTD_MAX_AXIS) return false;
    bool seen[CTD_MAX_AXIS] = {false};
    for (int64_t axis : perm) {
        if (axis < 0 || axis >= rank || seen[axis]) return false;
        seen[axis] = true;
    }
    return true;
}

inline bool ResolveShape(const std::vector<int64_t>& raw, bool inputKnown, int64_t inputNumel,
                         std::vector<int64_t>& resolved)
{
    resolved = raw;
    int64_t infer = -1;
    int64_t product = 1;
    for (size_t i = 0; i < resolved.size(); ++i) {
        const int64_t dim = resolved[i];
        if (dim == -1) {
            if (infer >= 0) return false;
            infer = static_cast<int64_t>(i);
        } else if (dim < 0 || !Mul(product, dim, product)) {
            return false;
        }
    }
    if (!inputKnown) return true;
    if (infer >= 0) {
        if (product == 0 || inputNumel % product != 0) return false;
        resolved[infer] = inputNumel / product;
        product = inputNumel;
    }
    return product == inputNumel;
}

inline bool Validate(const std::vector<int64_t>& inputDims, bool inputRankUnknown,
                     const std::vector<int64_t>& perm, const std::vector<int64_t>& rawShape,
                     bool transposeFirst, std::vector<int64_t>& shape,
                     int64_t& inputNumel, bool& inputKnown)
{
    if (perm.size() > CTD_MAX_AXIS || rawShape.size() > CTD_MAX_AXIS) return false;
    inputKnown = !inputRankUnknown;
    inputNumel = 1;
    if (!inputRankUnknown) {
        for (int64_t dim : inputDims) {
            if (dim < 0) {
                inputKnown = false;
                continue;
            }
            if (inputKnown && !Mul(inputNumel, dim, inputNumel)) return false;
        }
    }
    const int64_t permRank = inputRankUnknown ? static_cast<int64_t>(perm.size())
                                               : static_cast<int64_t>(inputDims.size());
    if (!Permutation(perm, permRank)) return false;
    if (!transposeFirst && rawShape.size() != perm.size()) return false;
    if (!ResolveShape(rawShape, inputKnown, inputNumel, shape)) return false;
    return true;
}

inline bool ElementStrides(const std::vector<int64_t>& dims, std::vector<int64_t>& strides)
{
    strides.assign(dims.size(), 1);
    int64_t stride = 1;
    for (int64_t i = static_cast<int64_t>(dims.size()) - 1; i >= 0; --i) {
        if (dims[i] < 0) return false;
        strides[i] = stride;
        if (!Mul(stride, dims[i], stride)) return false;
    }
    return true;
}

inline bool BuildPlan(const std::vector<int64_t>& inputDims, const std::vector<int64_t>& perm,
                      const std::vector<int64_t>& shape, bool transposeFirst, int64_t elemSize,
                      int64_t coreNum, int64_t ubSize, ConfusionTransposeDTilingData& t)
{
    if (elemSize <= 0 || coreNum <= 0 || ubSize < 64 || inputDims.size() > CTD_MAX_AXIS ||
        shape.size() > CTD_MAX_AXIS || !Permutation(perm, static_cast<int64_t>(perm.size()))) return false;
    int64_t total = 1;
    for (int64_t dim : inputDims) {
        if (!Mul(total, dim, total)) return false;
    }
    std::vector<int64_t> baseDims = transposeFirst ? inputDims : shape;
    if (baseDims.size() != perm.size()) return false;
    std::vector<int64_t> baseStride;
    if (!ElementStrides(baseDims, baseStride)) return false;
    std::vector<int64_t> dims(perm.size());
    std::vector<int64_t> strides(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) {
        dims[i] = baseDims[perm[i]];
        strides[i] = baseStride[perm[i]];
    }
    std::vector<int64_t> mergedDims;
    std::vector<int64_t> mergedStrides;
    for (size_t i = 0; i < dims.size(); ++i) {
        if (!mergedDims.empty()) {
            int64_t expected;
            if (Mul(dims[i], strides[i], expected) && mergedStrides.back() == expected) {
                if (!Mul(mergedDims.back(), dims[i], mergedDims.back())) return false;
                mergedStrides.back() = strides[i];
                continue;
            }
        }
        mergedDims.push_back(dims[i]);
        mergedStrides.push_back(strides[i]);
    }
    t = ConfusionTransposeDTilingData{};
    t.elemSize = elemSize;
    t.totalNum = total;
    if (!Mul(total, elemSize, t.totalBytes)) return false;
    if (total == 0) {
        t.innerNum = 1;
        t.usedCores = 1;
        t.ubBytes = 32;
        return true;
    }
    t.isPureCopy = mergedDims.size() <= 1 && (mergedDims.empty() || mergedStrides[0] == 1);
    const bool contiguousInner = !mergedDims.empty() && mergedStrides.back() == 1;
    t.innerNum = contiguousInner ? mergedDims.back() : 1;
    t.axisNum = static_cast<int64_t>(mergedDims.size()) - (contiguousInner ? 1 : 0);
    if (t.axisNum > CTD_MAX_AXIS) return false;
    for (int64_t i = 0; i < t.axisNum; ++i) {
        t.axisSize[i] = mergedDims[i];
        t.axisInStride[i] = mergedStrides[i];
    }
    t.totalRows = total / t.innerNum;
    const int64_t jobs = t.isPureCopy ? total : t.totalRows;
    t.usedCores = jobs < coreNum ? jobs : coreNum;
    if (t.usedCores < 1) t.usedCores = 1;
    t.rowsPerCore = (t.totalRows + t.usedCores - 1) / t.usedCores;
    int64_t available = ubSize / (2 * CTD_BUFFER_NUM);
    if (available > 32768) available = 32768;
    t.ubBytes = (available / 32) * 32;
    if (t.ubBytes < 32) return false;
    int64_t rowBytes;
    if (!Mul(t.innerNum, elemSize, rowBytes)) return false;
    t.ubRows = rowBytes == 0 ? 1 : t.ubBytes / rowBytes;
    if (t.ubRows < 1) t.ubRows = 1;
    t.batchRows = 1;
    if (rowBytes % 32 == 0 && t.axisNum > 0 &&
        (t.axisInStride[t.axisNum - 1] * elemSize) % 32 == 0) {
        t.batchRows = t.axisSize[t.axisNum - 1] < 4095 ? t.axisSize[t.axisNum - 1] : 4095;
    }
    t.path = t.isPureCopy ? 0 : (t.innerNum == 1 || rowBytes < 8 ? 3 : (rowBytes % 32 == 0 ? 1 : 2));
    return true;
}

} // namespace ConfusionTransposeDHost
#endif
