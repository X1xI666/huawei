#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/ctc_loss_v2_tiling_data.h"
#include "../op_kernel/ctc_loss_v2_tiling_key.h"
namespace optiling {
namespace {
bool MulOk(int64_t a, int64_t b, int64_t& out)
{
    if (a < 0 || b < 0 || (a != 0 && b > std::numeric_limits<int64_t>::max() / a)) return false;
    out = a * b;
    return true;
}
int64_t Numel(const gert::Shape& shape)
{
    int64_t value = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t next;
        if (!MulOk(value, shape.GetDim(i), next)) return -1;
        value = next;
    }
    return value;
}
ge::graphStatus CtcLossV2TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetAttrs() == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 4; ++i) {
        if (context->GetInputShape(i) == nullptr || context->GetInputDesc(i) == nullptr) return ge::GRAPH_FAILED;
    }
    if (context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr) return ge::GRAPH_FAILED;
    const auto& lp = context->GetInputShape(0)->GetStorageShape();
    const auto& tg = context->GetInputShape(1)->GetStorageShape();
    const auto& il = context->GetInputShape(2)->GetStorageShape();
    const auto& tl = context->GetInputShape(3)->GetStorageShape();
    if (lp.GetDimNum() != 3 || (tg.GetDimNum() != 1 && tg.GetDimNum() != 2)) return ge::GRAPH_FAILED;
    const int64_t t = lp.GetDim(0), n = lp.GetDim(1), c = lp.GetDim(2);
    if (t <= 0 || n <= 0 || c <= 0 || Numel(il) != n || Numel(tl) != n) return ge::GRAPH_FAILED;
    const int64_t s = tg.GetDimNum() == 2 ? tg.GetDim(1) : (n == 1 ? tg.GetDim(0) : 1);
    if (s <= 0 || (tg.GetDimNum() == 2 && tg.GetDim(0) != n) ||
        s > (std::numeric_limits<int64_t>::max() - 1) / 2) return ge::GRAPH_FAILED;
    const auto indexType = context->GetInputDesc(1)->GetDataType();
    if (context->GetInputDesc(0)->GetDataType() != ge::DT_FLOAT ||
        (indexType != ge::DT_INT32 && indexType != ge::DT_INT64) ||
        context->GetInputDesc(2)->GetDataType() != indexType ||
        context->GetInputDesc(3)->GetDataType() != indexType) return ge::GRAPH_FAILED;
    const int64_t* blank = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const bool* zeroInfinity = context->GetAttrs()->GetAttrPointer<bool>(2);
    if (blank == nullptr || zeroInfinity == nullptr || *blank < 0 || *blank >= c) return ge::GRAPH_FAILED;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t coreNum = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (coreNum <= 0 || ubSize == 0) return ge::GRAPH_FAILED;
    const int64_t u = 2 * s + 1;
    const int64_t up = ((u + 7) / 8) * 8;
    const uint64_t requiredUb = static_cast<uint64_t>(2 * up + 16) * sizeof(float);
    if (requiredUb > ubSize) return ge::GRAPH_FAILED;
    int64_t nt, alphaSize;
    if (!MulOk(n, t, nt) || !MulOk(nt, u, alphaSize)) return ge::GRAPH_FAILED;
    CtcLossV2TilingData* tiling = context->GetTilingData<CtcLossV2TilingData>();
    if (tiling == nullptr) return ge::GRAPH_FAILED;
    tiling->t = t; tiling->n = n; tiling->c = c; tiling->s = s; tiling->u = u; tiling->up = up;
    tiling->blank = *blank; tiling->zeroInfinity = *zeroInfinity ? 1 : 0;
    tiling->indexIsInt64 = indexType == ge::DT_INT64 ? 1 : 0;
    // One core preserves the legacy sample-order overwrite behavior for N > 1.
    tiling->usedCores = 1; tiling->samplesPerCore = n; tiling->rowsPerFlush = 1;
    tiling->alphaSize = alphaSize; tiling->baseStride = t * up;
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    context->SetBlockDim(1);
    context->SetTilingKey(indexType == ge::DT_INT64
        ? GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus TilingParseForCtcLossV2([[maybe_unused]] gert::TilingParseContext* context) { return ge::GRAPH_SUCCESS; }
}
struct CtcLossV2CompileInfo {};
IMPL_OP_OPTILING(CtcLossV2).Tiling(CtcLossV2TilingFunc)
    .TilingParse<CtcLossV2CompileInfo>(TilingParseForCtcLossV2);
}
