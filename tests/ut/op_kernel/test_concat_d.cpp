#include "concat_d_tiling.h"
#include "../../../op_kernel/concat_d.cpp"
#include "../../../op_kernel/concat_d_schedule.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "gtest/gtest.h"

namespace {
void Run(const std::vector<int64_t>& sizes, int64_t outer, int64_t inner,
         int64_t es, int64_t rank, int64_t axis, bool saveSample = false)
{
    ConcatDTilingData t{};
    ASSERT_TRUE(ConcatDPlan::Build(sizes, rank, axis, outer, inner, es, 8, 262144, t));
    std::vector<uint8_t*> inputs;
    std::vector<std::vector<uint8_t>> host(sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i) {
        host[i].resize(outer * sizes[i] * inner * es);
        for (size_t k = 0; k < host[i].size(); ++k) host[i][k] = static_cast<uint8_t>(k * 37 + i * 19);
        if (saveSample) {
            const char* root = std::getenv("SAMPLE_DIR");
            ASSERT_NE(root, nullptr);
            std::ifstream f(std::string(root) + "/input/input_values_" + std::to_string(i) + ".bin", std::ios::binary);
            ASSERT_TRUE(f.good());
            f.read(reinterpret_cast<char*>(host[i].data()), host[i].size());
            ASSERT_EQ(f.gcount(), static_cast<std::streamsize>(host[i].size()));
        }
        inputs.push_back(static_cast<uint8_t*>(AscendC::GmAlloc(std::max<size_t>(32, host[i].size()))));
        if (!host[i].empty()) std::memcpy(inputs.back(), host[i].data(), host[i].size());
    }
    const size_t pointerOffset = 1 + (rank + 1) * sizes.size();
    std::vector<uint64_t> packed(pointerOffset + sizes.size(), 0);
    packed[0] = pointerOffset * 8;
    for (size_t i = 0; i < sizes.size(); ++i) {
        packed[1 + i * (rank + 1)] = static_cast<uint64_t>(rank) | (static_cast<uint64_t>(i) << 32);
        // This fixture uses ranks 1 or 3: [outer, size, inner], or [size].
        if (rank == 1) packed[2 + i * 2] = sizes[i];
        else {
            packed[2 + i * 4] = outer;
            packed[3 + i * 4] = sizes[i];
            packed[4 + i * 4] = inner;
        }
        packed[pointerOffset + i] = reinterpret_cast<uint64_t>(inputs[i]);
    }
    auto* desc = static_cast<uint8_t*>(AscendC::GmAlloc(packed.size() * 8));
    std::memcpy(desc, packed.data(), packed.size() * 8);
    auto* output = static_cast<uint8_t*>(AscendC::GmAlloc(t.totalBytes + 128));
    std::memset(output, 0xAB, t.totalBytes + 128);
    auto* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(t)));
    std::memcpy(tiling, &t, sizeof(t));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if (t.mode == 1) {
        ICPU_SET_TILING_KEY(1);
        ICPU_RUN_KF((concat_d<1>), t.usedCores, desc, output + 64, workspace, tiling);
    } else {
        ICPU_SET_TILING_KEY(0);
        ICPU_RUN_KF((concat_d<0>), t.usedCores, desc, output + 64, workspace, tiling);
    }
    std::vector<uint8_t> golden;
    for (int64_t row = 0; row < outer; ++row) {
        for (size_t i = 0; i < sizes.size(); ++i) {
            const size_t bytes = sizes[i] * inner * es;
            golden.insert(golden.end(), host[i].begin() + row * bytes, host[i].begin() + (row + 1) * bytes);
        }
    }
    EXPECT_TRUE(std::equal(golden.begin(), golden.end(), output + 64));
    for (int64_t k = 0; k < 64; ++k) {
        EXPECT_EQ(output[k], 0xAB);
        EXPECT_EQ(output[64 + t.totalBytes + k], 0xAB);
    }
    if (saveSample) {
        std::ofstream f(std::string(std::getenv("SAMPLE_DIR")) + "/output/output_data.bin", std::ios::binary);
        f.write(reinterpret_cast<char*>(output + 64), t.totalBytes);
        ASSERT_TRUE(f.good());
    }
    for (auto* ptr : inputs) AscendC::GmFree(ptr);
    AscendC::GmFree(desc); AscendC::GmFree(output); AscendC::GmFree(tiling); AscendC::GmFree(workspace);
}
TEST(ConcatDKernel, OfficialSample) { Run({3, 5}, 1, 1, 4, 1, 0, true); }
TEST(ConcatDKernel, OddByteRows) { Run({1, 7, 0, 13}, 127, 1, 1, 3, 1); }
TEST(ConcatDKernel, LargeMiddleAxis) { Run({7, 13, 33}, 17, 1024, 2, 3, 1); }
TEST(ConcatDKernel, MoreThan128Inputs) { Run(std::vector<int64_t>(129, 3), 3, 7, 8, 3, 1); }
TEST(ConcatDKernel, SingleInput) { Run({100003}, 1, 1, 8, 1, 0); }
TEST(ConcatDKernel, Empty) { Run({0, 0}, 1, 1, 4, 1, 0); }
} // namespace
