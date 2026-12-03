#include "case_io.h"
#include "acl/acl.h"
#include "aclnn_concat_d.h"
#include <dlfcn.h>
#include <iostream>
#include <memory>
#include <numeric>

namespace {
void Acl(aclError status)
{
    if (status != ACL_SUCCESS) throw std::runtime_error("ACL status=" + std::to_string(status));
}
struct Runtime {
    int device;
    aclrtStream stream = nullptr;
    explicit Runtime(int id) : device(id)
    {
        Acl(aclInit(nullptr)); Acl(aclrtSetDevice(device)); Acl(aclrtCreateStream(&stream));
    }
    ~Runtime()
    {
        if (stream) aclrtDestroyStream(stream);
        aclrtResetDevice(device); aclFinalize();
    }
};
struct Tensor {
    void* allocation = nullptr;
    aclTensor* tensor = nullptr;
    size_t bytes;
    size_t allocated;
    Tensor(const std::vector<int64_t>& shape, aclDataType dtype, size_t size, const std::vector<uint8_t>& raw)
        : bytes(size), allocated(size + 128)
    {
        Acl(aclrtMalloc(&allocation, allocated, ACL_MEM_MALLOC_HUGE_FIRST));
        std::vector<uint8_t> init(allocated, 0xAB);
        if (!raw.empty()) std::copy(raw.begin(), raw.end(), init.begin() + 64);
        Acl(aclrtMemcpy(allocation, allocated, init.data(), allocated, ACL_MEMCPY_HOST_TO_DEVICE));
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t k = static_cast<int64_t>(shape.size()) - 2; k >= 0; --k)
            CaseIO::Require(ConcatDPlan::Mul(strides[k + 1], shape[k + 1], strides[k]), "Stride overflow");
        tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                 shape.data(), shape.size(), static_cast<uint8_t*>(allocation) + 64);
        CaseIO::Require(tensor != nullptr, "aclCreateTensor failed");
    }
    ~Tensor() { if (tensor) aclDestroyTensor(tensor); if (allocation) aclrtFree(allocation); }
    std::vector<uint8_t> Read() const
    {
        std::vector<uint8_t> host(allocated);
        Acl(aclrtMemcpy(host.data(), host.size(), allocation, allocated, ACL_MEMCPY_DEVICE_TO_HOST));
        for (size_t k = 0; k < 64; ++k) {
            CaseIO::Require(host[k] == 0xAB && host[64 + bytes + k] == 0xAB, "Device output guard corrupted");
        }
        return std::vector<uint8_t>(host.begin() + 64, host.begin() + 64 + bytes);
    }
};
struct TensorList {
    aclTensorList* ptr;
    explicit TensorList(const std::vector<aclTensor*>& tensors) : ptr(aclCreateTensorList(tensors.data(), tensors.size()))
    { CaseIO::Require(ptr != nullptr, "aclCreateTensorList failed"); }
    ~TensorList() { aclDestroyTensorList(ptr); }
};
using WorkspaceFn = decltype(&aclnnConcatDGetWorkspaceSize);
using LaunchFn = decltype(&aclnnConcatD);

double Execute(WorkspaceFn get, LaunchFn launch, aclTensorList* inputs, int64_t axis,
               aclTensor* output, aclrtStream stream, bool timed)
{
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    Acl(get(inputs, axis, output, &bytes, &executor));
    void* workspace = nullptr;
    if (bytes) Acl(aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    aclrtEvent start = nullptr, end = nullptr;
    if (timed) {
        Acl(aclrtCreateEvent(&start)); Acl(aclrtCreateEvent(&end));
        Acl(aclrtRecordEvent(start, stream));
    }
    Acl(launch(workspace, bytes, executor, stream));
    float ms = 0;
    if (timed) {
        Acl(aclrtRecordEvent(end, stream)); Acl(aclrtSynchronizeEvent(end));
        Acl(aclrtEventElapsedTime(&ms, start, end));
        Acl(aclrtDestroyEvent(start)); Acl(aclrtDestroyEvent(end));
    } else {
        Acl(aclrtSynchronizeStream(stream));
    }
    if (workspace) Acl(aclrtFree(workspace));
    return ms * 1000.;
}
double Bench(WorkspaceFn get, LaunchFn launch, aclTensorList* inputs, int64_t axis,
             aclTensor* output, aclrtStream stream)
{
    for (int i = 0; i < 20; ++i) Execute(get, launch, inputs, axis, output, stream, false);
    double total = 0;
    for (int i = 0; i < 50; ++i) total += Execute(get, launch, inputs, axis, output, stream, true);
    return total / 50;
}
} // namespace

int main(int argc, char** argv)
{
    try {
        CaseIO::Require(argc >= 2, "Usage: aclnn_runner CASE_DIR [DEVICE] [--bench]");
        const std::filesystem::path dir = argv[1];
        const bool bench = argc > 3 && std::string(argv[3]) == "--bench";
        const auto c = CaseIO::Read(dir);
        ConcatDTilingData plan;
        CaseIO::Require(ConcatDPlan::Build(c.sizes, c.rank, c.axis < 0 ? c.axis + c.rank : c.axis,
                                         c.outer, c.inner, c.elemSize, 48, 262144, plan), "Invalid case plan");
        Runtime runtime(argc > 2 ? std::stoi(argv[2]) : 0);
        std::vector<std::unique_ptr<Tensor>> inputs;
        std::vector<aclTensor*> handles;
        for (int64_t i = 0; i < c.n; ++i) {
            const size_t bytes = c.outer * c.sizes[i] * c.inner * c.elemSize;
            auto raw = CaseIO::Bytes(dir / ("input_" + std::to_string(i) + ".bin"), bytes);
            inputs.push_back(std::make_unique<Tensor>(c.shapes[i], static_cast<aclDataType>(c.dtype), bytes, raw));
            handles.push_back(inputs.back()->tensor);
        }
        TensorList list(handles);
        Tensor output(c.output, static_cast<aclDataType>(c.dtype), plan.totalBytes, {});
        Execute(aclnnConcatDGetWorkspaceSize, aclnnConcatD, list.ptr, c.axis, output.tensor, runtime.stream, false);
        auto actual = output.Read();
        for (const auto& input : inputs) input->Read();
        CaseIO::Write(dir / "output.bin", actual.data(), actual.size());
        std::cout << "NPU_RUN guard=PASS bytes=" << plan.totalBytes << '\n';
        if (bench) {
            // Resolve the built-in Cat API explicitly; never compare the custom API with itself.
            void* library = dlopen("libopapi.so", RTLD_NOW | RTLD_LOCAL);
            CaseIO::Require(library != nullptr, "Cannot load built-in libopapi.so");
            auto get = reinterpret_cast<WorkspaceFn>(dlsym(library, "aclnnCatGetWorkspaceSize"));
            auto launch = reinterpret_cast<LaunchFn>(dlsym(library, "aclnnCat"));
            CaseIO::Require(get != nullptr && launch != nullptr, "Built-in aclnnCat symbols missing");
            const double custom = Bench(aclnnConcatDGetWorkspaceSize, aclnnConcatD, list.ptr, c.axis,
                                        output.tensor, runtime.stream);
            const double builtin = Bench(get, launch, list.ptr, c.axis, output.tensor, runtime.stream);
            CaseIO::Require(output.Read() == actual, "Built-in baseline output differs");
            CaseIO::Require(custom > 0 && builtin > 0, "Invalid device timing");
            std::cout << "BENCH custom_us=" << custom << " builtin_cat_us=" << builtin
                      << " speedup=" << builtin / custom << " warmup=20 repeats=50\n";
            dlclose(library);
        }
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
