#include <vector>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "confusion_transpose_d_common.h"

namespace ops {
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

bool ReadInputShape(const gert::Shape& shape, std::vector<int64_t>& dims, bool& unknownRank)
{
    unknownRank = shape.GetDimNum() == 1 && shape.GetDim(0) == -2;
    dims.clear();
    if (unknownRank) return true;
    dims.reserve(shape.GetDimNum());
    for (size_t i = 0; i < shape.GetDimNum(); ++i) dims.push_back(shape.GetDim(i));
    return true;
}

ge::graphStatus InferShapeConfusionTransposeD(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetOutputShape(0) == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::vector<int64_t> perm;
    std::vector<int64_t> rawShape;
    const auto* attrs = context->GetAttrs();
    const bool* transposeFirst = attrs->GetAttrPointer<bool>(2);
    if (!ReadList(attrs->GetListInt(0), perm) || !ReadList(attrs->GetListInt(1), rawShape) ||
        transposeFirst == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::vector<int64_t> inputDims;
    bool unknownRank;
    ReadInputShape(*context->GetInputShape(0), inputDims, unknownRank);
    std::vector<int64_t> shape;
    int64_t inputNumel;
    bool inputKnown;
    if (!ConfusionTransposeDHost::Validate(inputDims, unknownRank, perm, rawShape, *transposeFirst,
                                           shape, inputNumel, inputKnown)) {
        return ge::GRAPH_FAILED;
    }
    std::vector<int64_t> outputDims;
    if (*transposeFirst) {
        outputDims = shape;
    } else {
        outputDims.resize(perm.size());
        for (size_t i = 0; i < perm.size(); ++i) outputDims[i] = shape[perm[i]];
    }
    gert::Shape result;
    for (int64_t dim : outputDims) result.AppendDim(dim);
    *context->GetOutputShape(0) = result;
    return ge::GRAPH_SUCCESS;
}

} // namespace
IMPL_OP_INFERSHAPE(ConfusionTransposeD).InferShape(InferShapeConfusionTransposeD);
} // namespace ops
