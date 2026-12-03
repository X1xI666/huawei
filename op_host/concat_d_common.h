#ifndef CONCAT_D_COMMON_H
#define CONCAT_D_COMMON_H
#include <cstdint>
#include <limits>
#include "exe_graph/runtime/shape.h"

namespace ConcatDHost {
template<class Context>
inline size_t InputNum(const Context* context)
{
    if (context == nullptr || context->GetComputeNodeInfo() == nullptr ||
        context->GetComputeNodeInfo()->GetIrInputsNum() == 0) return 0;
    const auto* instance = context->GetComputeNodeInfo()->GetInputInstanceInfo(0);
    return instance == nullptr ? 0 : instance->GetInstanceNum();
}
inline bool UnknownRank(const gert::Shape& s) { return s.GetDimNum() == 1 && s.GetDim(0) == -2; }
inline int64_t Rank(const gert::Shape& s) { return s.GetDimNum() == 0 ? 1 : s.GetDimNum(); }
inline int64_t Dim(const gert::Shape& s, size_t k) { return s.GetDimNum() == 0 ? 1 : s.GetDim(k); }
inline bool Axis(int64_t raw, int64_t rank, int64_t& axis)
{
    if (raw < -rank || raw >= rank) return false;
    axis = raw < 0 ? raw + rank : raw;
    return true;
}
} // namespace ConcatDHost
#endif
