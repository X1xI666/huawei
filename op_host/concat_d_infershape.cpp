#include <vector>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "concat_d_common.h"
#include "../op_kernel/concat_d_schedule.h"

namespace ops {
static ge::graphStatus InferShapeConcatD(gert::InferShapeContext* context)
{
    const size_t n = ConcatDHost::InputNum(context);
    if (n == 0 || n > std::numeric_limits<uint32_t>::max() || context->GetAttrs() == nullptr ||
        context->GetOutputShape(0) == nullptr) return ge::GRAPH_FAILED;
    const auto* rawAxis = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (rawAxis == nullptr) return ge::GRAPH_FAILED;
    int64_t rank = 0;
    bool unknownRank = false;
    for (size_t i = 0; i < n; ++i) {
        const auto* s = context->GetDynamicInputShape(0, i);
        const auto* d = context->GetDynamicInputDesc(0, i);
        const auto* first = context->GetDynamicInputDesc(0, 0);
        if (s == nullptr || d == nullptr || first == nullptr || d->GetDataType() != first->GetDataType())
            return ge::GRAPH_FAILED;
        if (ConcatDHost::UnknownRank(*s)) { unknownRank = true; continue; }
        const int64_t r = ConcatDHost::Rank(*s);
        if (rank != 0 && rank != r) return ge::GRAPH_FAILED;
        rank = r;
    }
    int64_t axis = 0;
    if (rank != 0 && !ConcatDHost::Axis(*rawAxis, rank, axis)) return ge::GRAPH_FAILED;
    if (rank == 0) {
        context->GetOutputShape(0)->SetDimNum(1);
        context->GetOutputShape(0)->SetDim(0, -2);
        return ge::GRAPH_SUCCESS;
    }
    std::vector<int64_t> known(rank, -1);
    std::vector<bool> unknown(rank, false);
    int64_t concatLen = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& s = *context->GetDynamicInputShape(0, i);
        if (ConcatDHost::UnknownRank(s)) continue;
        for (int64_t k = 0; k < rank; ++k) {
            const int64_t v = ConcatDHost::Dim(s, k);
            if (v < -1) return ge::GRAPH_FAILED;
            if (v == -1) { unknown[k] = true; continue; }
            if (k == axis) {
                if (!ConcatDPlan::Add(concatLen, v, concatLen)) return ge::GRAPH_FAILED;
            } else {
                if (known[k] != -1 && known[k] != v) return ge::GRAPH_FAILED;
                known[k] = v;
            }
        }
    }
    auto* out = context->GetOutputShape(0);
    if (unknownRank) {
        out->SetDimNum(1);
        out->SetDim(0, -2);
    } else {
        out->SetDimNum(rank);
        for (int64_t k = 0; k < rank; ++k)
            out->SetDim(k, unknown[k] ? -1 : (k == axis ? concatLen : known[k]));
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(ConcatD).InferShape(InferShapeConcatD);
} // namespace ops
