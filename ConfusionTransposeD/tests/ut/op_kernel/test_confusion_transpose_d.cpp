#include "confusion_transpose_d_tiling.h"
#include "../../../op_kernel/confusion_transpose_d.cpp"
#include <cstdlib>
#include <fstream>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"

TEST(ConfusionTransposeDKernelTest, OfficialNonAlignedInner)
{
    constexpr size_t bytes = 120 * sizeof(float);
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(ConfusionTransposeDTilingData)));
    { std::ifstream input(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(input.good());
      input.read(reinterpret_cast<char*>(x), bytes); ASSERT_EQ(input.gcount(), bytes); }
    auto* data = reinterpret_cast<ConfusionTransposeDTilingData*>(tiling);
    *data = ConfusionTransposeDTilingData{};
    data->elemSize = 4;
    data->totalNum = 120;
    data->totalBytes = 480;
    data->totalRows = 24;
    data->innerNum = 5;
    data->usedCores = 24;
    data->rowsPerCore = 1;
    data->axisNum = 3;
    data->ubBytes = 32768;
    data->ubRows = 1638;
    data->batchRows = 1;
    data->isPureCopy = 0;
    data->path = 2;
    data->axisSize[0] = 2; data->axisSize[1] = 4; data->axisSize[2] = 3;
    data->axisInStride[0] = 60; data->axisInStride[1] = 5; data->axisInStride[2] = 20;
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((confusion_transpose_d<1>), 24, x, y, workspace, tiling);
    std::vector<uint8_t> output(bytes);
    std::memcpy(output.data(), y, bytes);
    { std::ofstream file(root + "/output/y.bin", std::ios::binary);
      file.write(reinterpret_cast<const char*>(output.data()), output.size()); }
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
