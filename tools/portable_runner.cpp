#include "case_io.h"
#include "../op_kernel/concat_d.h"
#include <iostream>

namespace {
struct Buffer {
    std::vector<uint8_t> storage;
    uint8_t* ptr;
    size_t bytes;
    explicit Buffer(size_t n, size_t offset = 0) : storage(n + 256, 0xAB), bytes(n)
    {
        auto address = (reinterpret_cast<uintptr_t>(storage.data()) + 31) / 32 * 32;
        ptr = reinterpret_cast<uint8_t*>(address) + 64 + offset;
        AscendC::ranges.push_back({ptr, n});
    }
    void Check() const
    {
        for (const auto* p = storage.data(); p < ptr; ++p) CaseIO::Require(*p == 0xAB, "Head sentinel changed");
        for (const auto* p = ptr + bytes; p < storage.data() + storage.size(); ++p)
            CaseIO::Require(*p == 0xAB, "Tail sentinel changed");
    }
};
template<class T, uint32_t M> void Launch(uint8_t* desc, uint8_t* out, const ConcatDTilingData& t)
{
    for (int64_t core = 0; core < t.usedCores; ++core) {
        AscendC::blockIndex = core;
        NsConcatD::ConcatD<T, M> op;
        op.Init(desc, out, &t); op.Process();
    }
}
void PlanChecks()
{
    ConcatDTilingData t;
    const auto max = std::numeric_limits<int64_t>::max();
    CaseIO::Require(!ConcatDPlan::Build({max, 1}, 1, 0, 1, 1, 1, 48, 262144, t), "Missed sum overflow");
    CaseIO::Require(!ConcatDPlan::Build({max / 2}, 1, 0, 4, 1, 8, 48, 262144, t), "Missed byte overflow");
    CaseIO::Require(!ConcatDPlan::Build({-1, 2}, 1, 0, 1, 1, 4, 48, 262144, t), "Negative size accepted");
    CaseIO::Require(!ConcatDPlan::Build({2}, 1, 0, 1, 1, 4, 0, 262144, t), "Zero cores accepted");
    CaseIO::Require(ConcatDPlan::Build({0, 0}, 1, 0, 1, 1, 4, 48, 262144, t) && t.totalBytes == 0,
                    "Empty output failed");
    CaseIO::Require(ConcatDPlan::Build({536870913, 7}, 1, 0, 1, 1, 8, 48, 262144, t), "Large plan failed");
    CaseIO::Require(t.totalBytes > (int64_t{1} << 32), "Large plan truncated");
    CaseIO::Require(t.usedCores == 48 && (t.usedCores - 1) * t.coreBytes < t.totalBytes,
                    "Core plan contains empty cores");
    std::cout << "PASS: portable overflow/empty/>4GiB scheduling checks\n";
}
} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { PlanChecks(); return 0; }
        if (argc < 2) throw std::runtime_error("Usage: portable_runner CASE_DIR [misalign] [--legacy-list-size]");
        const std::filesystem::path dir = argv[1];
        const auto c = CaseIO::Read(dir);
        ConcatDTilingData t;
        const int64_t axis = c.axis < 0 ? c.axis + c.rank : c.axis;
        CaseIO::Require(ConcatDPlan::Build(c.sizes, c.rank, axis, c.outer, c.inner, c.elemSize,
                                         48, 262144, t), "Cannot build plan");
        AscendC::ranges.clear();
        size_t misalign = 0;
        AscendC::listSizeOverride = -1;
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "misalign") misalign = c.elemSize;
            else if (std::string(argv[i]) == "--legacy-list-size") AscendC::listSizeOverride = 1;
            else throw std::runtime_error("Unknown portable runner option");
        }
        std::vector<std::unique_ptr<Buffer>> inputs;
        for (int64_t i = 0; i < c.n; ++i) {
            const auto size = c.outer * c.sizes[i] * c.inner * c.elemSize;
            auto raw = CaseIO::Bytes(dir / ("input_" + std::to_string(i) + ".bin"), size);
            inputs.push_back(std::make_unique<Buffer>(size, misalign));
            if (size) std::memcpy(inputs.back()->ptr, raw.data(), size);
        }
        Buffer output(t.totalBytes, misalign);
        const size_t offset = 1 + (c.rank + 1) * c.n;
        std::vector<uint64_t> descriptor(offset + c.n);
        descriptor[0] = offset * 8;
        for (int64_t i = 0; i < c.n; ++i) {
            descriptor[1 + i * (c.rank + 1)] = c.rank | (static_cast<uint64_t>(i) << 32);
            for (int64_t k = 0; k < c.rank; ++k) descriptor[2 + i * (c.rank + 1) + k] = c.shapes[i][k];
            descriptor[offset + i] = reinterpret_cast<uint64_t>(inputs[i]->ptr);
        }
        auto* desc = reinterpret_cast<uint8_t*>(descriptor.data());
        if (t.mode == 1) {
            if (c.elemSize % 4 == 0) Launch<uint32_t, 1>(desc, output.ptr, t);
            else if (c.elemSize == 2) Launch<uint16_t, 1>(desc, output.ptr, t);
            else Launch<uint8_t, 1>(desc, output.ptr, t);
        } else {
            if (c.elemSize % 4 == 0) Launch<uint32_t, 0>(desc, output.ptr, t);
            else if (c.elemSize == 2) Launch<uint16_t, 0>(desc, output.ptr, t);
            else Launch<uint8_t, 0>(desc, output.ptr, t);
        }
        output.Check();
        for (const auto& b : inputs) b->Check();
        CaseIO::Write(dir / "output.bin", output.ptr, t.totalBytes);
        std::cout << "PORTABLE_PASS guard=PASS mode=" << t.mode << " cores=" << t.usedCores
                  << " bytes=" << t.totalBytes << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
