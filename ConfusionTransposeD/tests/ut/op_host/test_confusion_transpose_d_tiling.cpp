#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

namespace ConfusionTransposeDUT {
using namespace ge;

struct Case {
    const char* name;
    std::vector<int64_t> x;
    std::vector<int64_t> y;
    std::vector<int64_t> perm;
    std::vector<int64_t> shape;
    bool tf;
    uint64_t key;
};

static const Case cases[] = {
    {"true_official", {2, 3, 4, 5}, {2, 4, 3, 5}, {0, 2, 1, 3}, {2, 4, 3, 5}, true, 1},
    {"false_branch", {2, 3, 4, 5}, {2, 3, 4, 5}, {0, 2, 1, 3}, {2, 4, 3, 5}, false, 1},
    {"identity", {2, 3, 5}, {2, 3, 5}, {0, 1, 2}, {2, 3, 5}, true, 0},
    {"infer_minus_one", {2, 3, 5}, {2, 3, 5}, {0, 1, 2}, {2, -1, 5}, false, 0},
};

struct CompileInfo {} compileInfo;

class TilingTest : public testing::TestWithParam<Case> {};

TEST_P(TilingTest, Generalized)
{
    const auto& c = GetParam();
    gert::StorageShape xShape = {c.x, c.x};
    gert::StorageShape yShape = {c.y, c.y};
    std::vector<gert::TilingContextPara::TensorDescription> inputs{{xShape, DT_FLOAT, FORMAT_ND}};
    std::vector<gert::TilingContextPara::TensorDescription> outputs{{yShape, DT_FLOAT, FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs{
        {"perm", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>(c.perm)},
        {"shape", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>(c.shape)},
        {"transpose_first", Ops::Math::AnyValue::CreateFrom<bool>(c.tf)},
    };
    gert::TilingContextPara para("ConfusionTransposeD", inputs, outputs, attrs, &compileInfo,
                                  64, 262144, 4096);
    ExecuteTestCase(para, GRAPH_SUCCESS, c.key, std::vector<size_t>{0});
}

INSTANTIATE_TEST_SUITE_P(ConfusionTransposeD, TilingTest, testing::ValuesIn(cases),
    [](const testing::TestParamInfo<Case>& info) { return info.param.name; });
} // namespace ConfusionTransposeDUT
