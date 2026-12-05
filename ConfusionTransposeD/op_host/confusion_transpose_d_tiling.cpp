#include <limits>
#include <vector>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "confusion_transpose_d_common.h"
#include "../op_kernel/confusion_transpose_d_tiling_key.h"

namespace optiling {
namespace {

template <typename VectorT>
bool ReadList(const VectorT* value, std::vector<int64_t>& result)
{
    if (value == nullptr) return false;
    const size_t size = value->GetSize();
    const auto* data = reinterpret_cast<const int64_t*>(value->GetData());
    if (size != 0 && data == nullptr) return false;
    result.assign(data, data + size);
    return true;
}

int64_t ElementBytes(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_INT8: case ge::DT_UINT8: return 1;
        case ge::DT_FLOAT16: case ge::DT_BF16: case ge::DT_INT16: case ge::DT_UINT16: return 2;
        case ge::DT_FLOAT: case ge::DT_INT32: case ge::DT_UINT32: return 4;
        case ge::DT_INT64: case ge::DT_UINT64: return 8;
        default: return 0;
    }
}

bool ShapeVector(const gert::Shape& shape, std::vector<int64_t>& dims)
{
    if (shape.GetDimNum() == 1 && shape.GetDim(0) == -2) return false;
    dims.clear();
    dims.reserve(shape.GetDimNum());
    for (size_t i = 0; i < shape.GetDimNum(); ++i) dims.push_back(shape.GetDim(i));
    return true;
}

ge::graphStatus BuildTiling(gert::TilingContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputDesc(0) == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetOutputDesc(0) == nullptr || context->GetAttrs() == nullptr ||
        context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    std::vector<int64_t> perm;
    std::vector<int64_t> rawShape;
    const bool* transposeFirst = attrs->GetAttrPointer<bool>(2);
    if (!ReadList(attrs->GetListInt(0), perm) || !ReadList(attrs->GetListInt(1), rawShape) ||
        transposeFirst == nullptr) return ge::GRAPH_FAILED;
    std::vector<int64_t> inputDims;
    if (!ShapeVector(context->GetInputShape(0)->GetStorageShape(), inputDims)) return ge::GRAPH_FAILED;
    std::vector<int64_t> shape;
    int64_t inputNumel;
    bool inputKnown;
    if (!ConfusionTransposeDHost::Validate(inputDims, false, perm, rawShape, *transposeFirst,
                                           shape, inputNumel, inputKnown) || !inputKnown) {
        return ge::GRAPH_FAILED;
    }
    const auto* inputDesc = context->GetInputDesc(0);
    const auto* outputDesc = context->GetOutputDesc(0);
    const int64_t elemSize = ElementBytes(inputDesc->GetDataType());
    if (elemSize == 0 || inputDesc->GetStorageFormat() != ge::FORMAT_ND ||
        outputDesc->GetStorageFormat() != ge::FORMAT_ND ||
        outputDesc->GetDataType() != inputDesc->GetDataType()) return ge::GRAPH_FAILED;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (cores <= 0 || ubSize > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<ConfusionTransposeDTilingData>();
    if (tiling == nullptr || !ConfusionTransposeDHost::BuildPlan(
            inputDims, perm, shape, *transposeFirst, elemSize, cores,
            static_cast<int64_t>(ubSize), *tiling)) return ge::GRAPH_FAILED;
    std::vector<int64_t> expected = *transposeFirst ? shape : std::vector<int64_t>(perm.size());
    if (!*transposeFirst) {
        for (size_t i = 0; i < perm.size(); ++i) expected[i] = shape[perm[i]];
    }
    const auto& outputShape = context->GetOutputShape(0)->GetStorageShape();
    if (outputShape.GetDimNum() != expected.size()) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (outputShape.GetDim(i) != expected[i]) return ge::GRAPH_FAILED;
    }
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    context->SetBlockDim(tiling->usedCores);
    context->SetTilingKey(tiling->isPureCopy
        ? GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    const ge::graphStatus result = BuildTiling(context);
    if (result != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "Invalid ConfusionTransposeD shape, attrs, dtype, format or platform");
    }
    return result;
}

ge::graphStatus TilingParseForConfusionTransposeD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
} // namespace

struct ConfusionTransposeDCompileInfo {};
IMPL_OP_OPTILING(ConfusionTransposeD)
    .Tiling(ConfusionTransposeDTilingFunc)
    .TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);
} // namespace optiling
