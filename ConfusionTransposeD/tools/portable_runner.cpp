#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "../op_host/confusion_transpose_d_common.h"
#include "../op_kernel/confusion_transpose_d.h"

namespace {
int64_t Product(const std::vector<int64_t>& dims)
{
    return std::accumulate(dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>());
}

std::vector<uint8_t> Expected(const std::vector<uint8_t>& input, const std::vector<int64_t>& xShape,
                              const std::vector<int64_t>& perm, const std::vector<int64_t>& shape,
                              bool transposeFirst, int64_t elemSize)
{
    const auto& base = transposeFirst ? xShape : shape;
    std::vector<int64_t> stride(base.size(), 1);
    for (int64_t i = static_cast<int64_t>(base.size()) - 2; i >= 0; --i)
        stride[i] = stride[i + 1] * base[i + 1];
    std::vector<int64_t> outDims(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) outDims[i] = base[perm[i]];
    const int64_t total = Product(xShape);
    std::vector<uint8_t> output(total * elemSize);
    for (int64_t linear = 0; linear < total; ++linear) {
        int64_t remaining = linear;
        int64_t source = 0;
        for (int64_t i = static_cast<int64_t>(outDims.size()) - 1; i >= 0; --i) {
            source += (remaining % outDims[i]) * stride[perm[i]];
            remaining /= outDims[i];
        }
        std::memcpy(output.data() + linear * elemSize, input.data() + source * elemSize, elemSize);
    }
    return output;
}

template<class T>
void RunKernel(uint8_t* input, uint8_t* output, ConfusionTransposeDTilingData& plan)
{
    for (int64_t core = 0; core < plan.usedCores; ++core) {
        AscendC::blockIndex = static_cast<uint32_t>(core);
        NsConfusionTransposeD::ConfusionTransposeD<T> op;
        op.Init(input, output, &plan);
        op.Process();
    }
}

void One(const std::vector<int64_t>& xShape, const std::vector<int64_t>& perm,
         const std::vector<int64_t>& shape, bool transposeFirst, int64_t elemSize)
{
    ConfusionTransposeDTilingData plan;
    if (!ConfusionTransposeDHost::BuildPlan(xShape, perm, shape, transposeFirst, elemSize, 48, 256 * 1024, plan))
        throw std::runtime_error("plan rejected legal case");
    const int64_t bytes = Product(xShape) * elemSize;
    std::vector<uint8_t> input(bytes);
    for (int64_t i = 0; i < bytes; ++i) input[i] = static_cast<uint8_t>((i * 131 + 17) & 255);
    std::vector<uint8_t> guarded(bytes + 128, 0xab);
    uint8_t* output = guarded.data() + 64;
    AscendC::ranges = {{input.data(), input.size()}, {output, static_cast<size_t>(bytes)}};
    if (elemSize % 4 == 0) RunKernel<uint32_t>(input.data(), output, plan);
    else if (elemSize == 2) RunKernel<uint16_t>(input.data(), output, plan);
    else RunKernel<uint8_t>(input.data(), output, plan);
    const auto expected = Expected(input, xShape, perm, shape, transposeFirst, elemSize);
    if (!std::equal(expected.begin(), expected.end(), output)) {
        std::cerr << "kernel mismatch tf=" << transposeFirst << " elem=" << elemSize << " x=";
        for (auto v : xShape) std::cerr << v << ',';
        std::cerr << " perm=";
        for (auto v : perm) std::cerr << v << ',';
        std::cerr << " reshape=";
        for (auto v : shape) std::cerr << v << ',';
        std::cerr << " plan inner=" << plan.innerNum << " axes=" << plan.axisNum << std::endl;
        throw std::runtime_error("kernel mismatch");
    }
    if (!std::all_of(guarded.begin(), guarded.begin() + 64, [](uint8_t x) { return x == 0xab; }) ||
        !std::all_of(guarded.end() - 64, guarded.end(), [](uint8_t x) { return x == 0xab; }))
        throw std::runtime_error("output guard modified");
}
} // namespace

int main()
{
    int64_t count = 0;
    std::mt19937_64 rng(2323);
    for (int rank = 1; rank <= 5; ++rank) {
        for (int sample = 0; sample < 80; ++sample) {
            std::vector<int64_t> shape(rank);
            for (auto& dim : shape) dim = 1 + static_cast<int64_t>(rng() % 7);
            std::vector<int64_t> perm(rank);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            for (bool tf : {false, true}) {
                for (int64_t elem : {int64_t{1}, int64_t{2}, int64_t{4}, int64_t{8}}) {
                    One(shape, perm, shape, tf, elem);
                    ++count;
                }
            }
            if (rank > 1) {
                std::vector<int64_t> reshape(rank, 1);
                reshape[0] = Product(shape);
                for (int64_t elem : {int64_t{1}, int64_t{4}}) {
                    One(shape, perm, reshape, false, elem);
                    ++count;
                }
            }
        }
    }
    One({2, 3, 4, 5}, {0, 2, 1, 3}, {2, 4, 3, 5}, true, 4);
    One({2, 3, 4, 5}, {3, 2, 1, 0}, {2, 3, 2, 2, 5}, true, 2);
    std::cout << "PORTABLE KERNEL PASS: " << count + 2 << " cases" << std::endl;
}
