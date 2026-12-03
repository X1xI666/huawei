#include <limits>
#include <vector>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "concat_d_common.h"
#include "../op_kernel/concat_d_schedule.h"
#include "../op_kernel/concat_d_tiling_key.h"

namespace optiling {
static int64_t ElementBytes(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_INT8: case ge::DT_UINT8: return 1;
        case ge::DT_FLOAT16: case ge::DT_BF16: case ge::DT_INT16: case ge::DT_UINT16: return 2;
        case ge::DT_FLOAT: case ge::DT_INT32: case ge::DT_UINT32: return 4;
        case ge::DT_INT64: case ge::DT_UINT64: return 8;
        default: return 0;
    }
}
static ge::graphStatus BuildTiling(gert::TilingContext* context)
{
    const size_t n = ConcatDHost::InputNum(context);
    if (n == 0 || n > std::numeric_limits<uint32_t>::max() || context->GetAttrs() == nullptr ||
        context->GetPlatformInfo() == nullptr) return ge::GRAPH_FAILED;
    const auto* attr = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const auto* first = context->GetDynamicInputShape(0, 0);
    const auto* firstDesc = context->GetDynamicInputDesc(0, 0);
    if (attr == nullptr || first == nullptr || firstDesc == nullptr) return ge::GRAPH_FAILED;
    const auto& shape = first->GetStorageShape();
    const int64_t rank = ConcatDHost::Rank(shape);
    int64_t axis;
    if (!ConcatDHost::Axis(*attr, rank, axis)) return ge::GRAPH_FAILED;
    const int64_t elemSize = ElementBytes(firstDesc->GetDataType());
    if (elemSize == 0) return ge::GRAPH_FAILED;
    int64_t outer = 1;
    int64_t inner = 1;
    for (int64_t k = 0; k < rank; ++k) {
        const int64_t d = ConcatDHost::Dim(shape, k);
        if (d < 0) return ge::GRAPH_FAILED;
        if (k < axis && !ConcatDPlan::Mul(outer, d, outer)) return ge::GRAPH_FAILED;
        if (k > axis && !ConcatDPlan::Mul(inner, d, inner)) return ge::GRAPH_FAILED;
    }
    std::vector<int64_t> sizes;
    sizes.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const auto* s = context->GetDynamicInputShape(0, i);
        const auto* d = context->GetDynamicInputDesc(0, i);
        if (s == nullptr || d == nullptr || d->GetDataType() != firstDesc->GetDataType() ||
            d->GetStorageFormat() != ge::FORMAT_ND || ConcatDHost::Rank(s->GetStorageShape()) != rank)
            return ge::GRAPH_FAILED;
        for (int64_t k = 0; k < rank; ++k) {
            const int64_t v = ConcatDHost::Dim(s->GetStorageShape(), k);
            if (v < 0 || (k != axis && v != ConcatDHost::Dim(shape, k))) return ge::GRAPH_FAILED;
        }
        sizes.push_back(ConcatDHost::Dim(s->GetStorageShape(), axis));
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return ge::GRAPH_FAILED;
    auto* t = context->GetTilingData<ConcatDTilingData>();
    if (t == nullptr || !ConcatDPlan::Build(sizes, rank, axis, outer, inner, elemSize, cores,
                                         static_cast<int64_t>(ubSize), *t)) return ge::GRAPH_FAILED;
    const auto* output = context->GetOutputShape(0);
    const auto* outputDesc = context->GetOutputDesc(0);
    if (output == nullptr || outputDesc == nullptr || outputDesc->GetDataType() != firstDesc->GetDataType() ||
        outputDesc->GetStorageFormat() != ge::FORMAT_ND ||
        static_cast<int64_t>(output->GetStorageShape().GetDimNum()) != rank) return ge::GRAPH_FAILED;
    for (int64_t k = 0; k < rank; ++k) {
        if (output->GetStorageShape().GetDim(k) != (k == axis ? t->concatLen : ConcatDHost::Dim(shape, k)))
            return ge::GRAPH_FAILED;
    }
    auto* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    context->SetBlockDim(t->usedCores);
    context->SetTilingKey(t->mode == 1 ? GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_1)
                                     : GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus ConcatDTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto result = BuildTiling(context);
    if (result != ge::GRAPH_SUCCESS) OP_LOGE(context, "Invalid ConcatD metadata, shape, dtype, format or platform");
    return result;
}
static ge::graphStatus TilingParseForConcatD([[maybe_unused]] gert::TilingParseContext* context)
{ return ge::GRAPH_SUCCESS; }
struct ConcatDCompileInfo {};
IMPL_OP_OPTILING(ConcatD).Tiling(ConcatDTilingFunc).TilingParse<ConcatDCompileInfo>(TilingParseForConcatD);
} // namespace optiling
