#include <sstream>
#include <cstring>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "concat_d_tiling_data.h"

namespace {
struct ConcatDCompileInfo {} compileInfo;
using Desc = gert::TilingContextPara::TensorDescription;

void Check(std::initializer_list<int64_t> a, std::initializer_list<int64_t> b,
           std::initializer_list<int64_t> out, ge::DataType dtype, int64_t axis,
           ge::graphStatus status, const ConcatDTilingData& expected = {})
{
    std::vector<Desc> inputs{{gert::StorageShape{a, a}, dtype, ge::FORMAT_ND},
                             {gert::StorageShape{b, b}, dtype, ge::FORMAT_ND}};
    std::vector<Desc> outputs{{gert::StorageShape{out, out}, dtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs{
        {"concat_dim", Ops::Math::AnyValue::CreateFrom<int64_t>(axis)}};
    gert::TilingContextPara p("ConcatD", inputs, outputs, attrs, &compileInfo, 64, 262144, 4096);
    // One IR input, two runtime instances. NodeIoNum(2,1) models a different ABI.
    p.inputInstanceNum_ = {2};
    p.outputInstanceNum_ = {1};
    std::ostringstream values;
    const auto* bytes = reinterpret_cast<const uint8_t*>(&expected);
    for (size_t offset = 0; offset < sizeof(expected); offset += sizeof(int64_t)) {
        int64_t v;
        std::memcpy(&v, bytes + offset, sizeof(v));
        values << v << ' ';
    }
    ExecuteTestCase(p, status, expected.mode, values.str(), {0});
}

ConcatDTilingData Expected(int64_t rank, int64_t axis, int64_t outer, int64_t inner,
                          int64_t es, int64_t total, int64_t core, int64_t ub)
{
    ConcatDTilingData t{};
    t.rank = rank; t.concatDim = axis; t.outer = outer; t.inner = inner;
    t.inputNum = 2; t.elemSize = es; t.concatLen = 8;
    t.totalBytes = total; t.coreBytes = core; t.ubBytes = ub;
    t.rowBytes = 8 * inner * es;
    t.concatSizes[0] = 3; t.concatSizes[1] = 5; t.prefixSizes[1] = 3;
    return t;
}
TEST(ConcatDTiling, AxisZeroFloat)
{
    Check({3}, {5}, {8}, ge::DT_FLOAT, 0, ge::GRAPH_SUCCESS, Expected(1, 0, 1, 1, 4, 32, 32, 32));
}
TEST(ConcatDTiling, NegativeLastAxisHalf)
{
    auto t = Expected(2, 1, 2, 1, 2, 32, 32, 64);
    t.mode = 1; t.rowsPerTile = 2;
    Check({2, 3}, {2, 5}, {2, 8}, ge::DT_FLOAT16, -1, ge::GRAPH_SUCCESS, t);
}
TEST(ConcatDTiling, MiddleAxisInt32)
{
    Check({2, 3, 4}, {2, 5, 4}, {2, 8, 4}, ge::DT_INT32, 1,
          ge::GRAPH_SUCCESS, Expected(3, 1, 2, 4, 4, 256, 256, 64));
}
TEST(ConcatDTiling, InvalidAxis)
{ Check({3}, {5}, {8}, ge::DT_FLOAT, 1, ge::GRAPH_FAILED); }
TEST(ConcatDTiling, NonAxisMismatch)
{ Check({2, 3}, {4, 5}, {2, 8}, ge::DT_FLOAT, 1, ge::GRAPH_FAILED); }
TEST(ConcatDTiling, WrongOutput)
{ Check({3}, {5}, {3}, ge::DT_FLOAT, 0, ge::GRAPH_FAILED); }

void Infer(std::initializer_list<int64_t> a, std::initializer_list<int64_t> b,
           int64_t axis, ge::graphStatus status, const std::vector<int64_t>& expected)
{
    using D = gert::InfershapeContextPara::TensorDescription;
    std::vector<D> inputs{{gert::StorageShape{a, a}, ge::DT_FLOAT, ge::FORMAT_ND},
                           {gert::StorageShape{b, b}, ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<D> outputs{{gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::InfershapeContextPara::OpAttr> attrs{
        {"concat_dim", Ops::Math::AnyValue::CreateFrom<int64_t>(axis)}};
    gert::InfershapeContextPara p("ConcatD", inputs, outputs, attrs, {2}, {1});
    ExecuteTestCase(p, status, {expected});
}
TEST(ConcatDInfer, NegativeAxis) { Infer({2, 3}, {2, 5}, -1, ge::GRAPH_SUCCESS, {2, 8}); }
TEST(ConcatDInfer, UnknownAxisLength) { Infer({2, -1}, {2, 5}, 1, ge::GRAPH_SUCCESS, {2, -1}); }
TEST(ConcatDInfer, UnknownOtherLength) { Infer({-1, 3}, {2, 5}, 1, ge::GRAPH_SUCCESS, {-1, 8}); }
TEST(ConcatDInfer, UnknownRank) { Infer({-2}, {2, 5}, 1, ge::GRAPH_SUCCESS, {-2}); }
TEST(ConcatDInfer, ScalarsAsVectors) { Infer({}, {}, -1, ge::GRAPH_SUCCESS, {2}); }
TEST(ConcatDInfer, InvalidAxis) { Infer({2, 3}, {2, 5}, -3, ge::GRAPH_FAILED, {}); }
TEST(ConcatDInfer, MismatchedRank) { Infer({2, 3}, {5}, 0, ge::GRAPH_FAILED, {}); }
TEST(ConcatDInfer, MismatchedDimension) { Infer({2, 3}, {4, 5}, 1, ge::GRAPH_FAILED, {}); }
} // namespace
