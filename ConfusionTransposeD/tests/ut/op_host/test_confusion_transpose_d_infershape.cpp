#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

namespace ConfusionTransposeDUT {
using namespace ge;

void CheckShape(const std::vector<int64_t>& x, const std::vector<int64_t>& perm,
                const std::vector<int64_t>& shape, bool tf, const std::vector<int64_t>& expected,
                graphStatus status = GRAPH_SUCCESS)
{
    gert::StorageShape inputShape = {x, x};
    gert::StorageShape outputShape = {{}, {}};
    std::vector<gert::InfershapeContextPara::TensorDescription> inputs{{inputShape, DT_FLOAT, FORMAT_ND}};
    std::vector<gert::InfershapeContextPara::TensorDescription> outputs{{outputShape, DT_FLOAT, FORMAT_ND}};
    std::vector<gert::InfershapeContextPara::OpAttr> attrs{
        {"perm", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>(perm)},
        {"shape", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>(shape)},
        {"transpose_first", Ops::Math::AnyValue::CreateFrom<bool>(tf)},
    };
    gert::InfershapeContextPara para("ConfusionTransposeD", inputs, outputs, attrs);
    ExecuteTestCase(para, status, status == GRAPH_SUCCESS
        ? std::vector<std::vector<int64_t>>{expected} : std::vector<std::vector<int64_t>>{});
}

TEST(ConfusionTransposeDInferShape, TrueCanChangeRank)
{ CheckShape({2, 3, 4, 5}, {0, 2, 1, 3}, {2, 12, 5}, true, {2, 12, 5}); }

TEST(ConfusionTransposeDInferShape, FalsePermutesOutputShape)
{ CheckShape({2, 3, 4, 5}, {0, 2, 1, 3}, {2, 4, 3, 5}, false, {2, 3, 4, 5}); }

TEST(ConfusionTransposeDInferShape, ResolvesMinusOne)
{ CheckShape({2, 3, 5}, {0, 1, 2}, {2, -1, 5}, false, {2, 3, 5}); }

TEST(ConfusionTransposeDInferShape, RejectsDuplicatePerm)
{ CheckShape({2, 3}, {0, 0}, {2, 3}, true, {}, GRAPH_FAILED); }

TEST(ConfusionTransposeDInferShape, RejectsNumelMismatch)
{ CheckShape({2, 3}, {0, 1}, {2, 4}, true, {}, GRAPH_FAILED); }
} // namespace ConfusionTransposeDUT
