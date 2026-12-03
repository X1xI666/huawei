#ifndef CONCAT_D_CASE_IO_H
#define CONCAT_D_CASE_IO_H
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "../op_kernel/concat_d_schedule.h"

namespace CaseIO {
struct Case {
    int dtype = 0;
    int64_t rank = 0, n = 0, axis = 0, elemSize = 0, outer = 1, inner = 1;
    std::vector<std::vector<int64_t>> shapes;
    std::vector<int64_t> output, sizes;
};
inline void Require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
inline Case Read(const std::filesystem::path& dir)
{
    std::ifstream f(dir / "descriptor.txt");
    Case c;
    Require(bool(f >> c.dtype >> c.elemSize >> c.rank >> c.n >> c.axis), "Cannot read case header");
    Require(c.rank > 0 && c.rank <= 64 && c.n > 0 && c.n <= 100000, "Bad case rank/count");
    Require(c.axis >= -c.rank && c.axis < c.rank, "Bad axis");
    const auto axis = c.axis < 0 ? c.axis + c.rank : c.axis;
    c.shapes.assign(c.n, std::vector<int64_t>(c.rank));
    int64_t sum = 0;
    for (int64_t i = 0; i < c.n; ++i) {
        for (int64_t k = 0; k < c.rank; ++k) {
            Require(bool(f >> c.shapes[i][k]) && c.shapes[i][k] >= 0, "Bad dimension");
            Require(i == 0 || k == axis || c.shapes[i][k] == c.shapes[0][k], "Mismatched shapes");
        }
        c.sizes.push_back(c.shapes[i][axis]);
        Require(ConcatDPlan::Add(sum, c.sizes.back(), sum), "Shape sum overflow");
    }
    c.output = c.shapes[0];
    c.output[axis] = sum;
    for (int64_t k = 0; k < c.rank; ++k) {
        if (k < axis) Require(ConcatDPlan::Mul(c.outer, c.output[k], c.outer), "Outer overflow");
        if (k > axis) Require(ConcatDPlan::Mul(c.inner, c.output[k], c.inner), "Inner overflow");
    }
    return c;
}
inline std::vector<uint8_t> Bytes(const std::filesystem::path& path, size_t expected)
{
    Require(std::filesystem::file_size(path) == expected, "Wrong input byte size");
    std::vector<uint8_t> raw(expected);
    std::ifstream f(path, std::ios::binary);
    if (expected) f.read(reinterpret_cast<char*>(raw.data()), expected);
    Require(bool(f), "Cannot read input");
    return raw;
}
inline void Write(const std::filesystem::path& path, const uint8_t* p, size_t bytes)
{
    std::ofstream f(path, std::ios::binary);
    if (bytes) f.write(reinterpret_cast<const char*>(p), bytes);
    Require(bool(f), "Cannot write output");
}
} // namespace CaseIO
#endif
