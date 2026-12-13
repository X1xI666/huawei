#include <cstdint>
#include <limits>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
namespace {
ge::graphStatus InferShapeCtcLossV2(gert::InferShapeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const gert::Shape* logProbs = context->GetInputShape(0);
    const gert::Shape* targets = context->GetInputShape(1);
    const gert::Shape* inputLengths = context->GetInputShape(2);
    const gert::Shape* targetLengths = context->GetInputShape(3);
    gert::Shape* loss = context->GetOutputShape(0);
    gert::Shape* alpha = context->GetOutputShape(1);
    if (logProbs == nullptr || targets == nullptr || inputLengths == nullptr ||
        targetLengths == nullptr || loss == nullptr || alpha == nullptr) return ge::GRAPH_FAILED;
    if (logProbs->GetDimNum() != 3) return ge::GRAPH_FAILED;
    const int64_t t = logProbs->GetDim(0);
    const int64_t n = logProbs->GetDim(1);
    const size_t targetRank = targets->GetDimNum();
    if (targetRank != 1 && targetRank != 2) return ge::GRAPH_FAILED;
    int64_t width = -1;
    if (targetRank == 2) width = targets->GetDim(1);
    else if (n == 1) width = targets->GetDim(0);
    else if (n >= 0) width = 1;
    int64_t u = -1;
    if (width >= 0 && width <= (std::numeric_limits<int64_t>::max() - 1) / 2) u = width * 2 + 1;
    gert::Shape lossShape;
    lossShape.AppendDim(n);
    gert::Shape alphaShape;
    alphaShape.AppendDim(n);
    alphaShape.AppendDim(t);
    alphaShape.AppendDim(u);
    *loss = lossShape;
    *alpha = alphaShape;
    return ge::GRAPH_SUCCESS;
}
}
IMPL_OP_INFERSHAPE(CtcLossV2).InferShape(InferShapeCtcLossV2);
}
