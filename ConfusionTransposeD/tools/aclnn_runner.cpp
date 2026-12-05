#include "acl/acl.h"
#include "aclnn_confusion_transpose_d.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void Check(aclError status)
{
    if (status != ACL_SUCCESS) throw std::runtime_error("ACL status=" + std::to_string(status));
}

void Require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

int64_t Product(const std::vector<int64_t>& dims)
{
    int64_t result = 1;
    for (int64_t dim : dims) result *= dim;
    return result;
}

std::vector<int64_t> ReadLine(std::istream& input, size_t count)
{
    std::vector<int64_t> values(count);
    for (auto& value : values) Require(static_cast<bool>(input >> value), "Bad descriptor");
    return values;
}

std::vector<uint8_t> ReadBytes(const std::string& path, size_t bytes)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    Require(input && input.tellg() == static_cast<std::streamoff>(bytes), "Bad input file: " + path);
    std::vector<uint8_t> result(bytes);
    input.seekg(0);
    if (bytes) input.read(reinterpret_cast<char*>(result.data()), bytes);
    return result;
}

struct Runtime {
    int device;
    aclrtStream stream = nullptr;
    explicit Runtime(int id) : device(id)
    {
        Check(aclInit(nullptr));
        Check(aclrtSetDevice(device));
        Check(aclrtCreateStream(&stream));
    }
    ~Runtime()
    {
        if (stream) aclrtDestroyStream(stream);
        aclrtResetDevice(device);
        aclFinalize();
    }
};

struct Tensor {
    void* allocation = nullptr;
    aclTensor* tensor = nullptr;
    size_t bytes;
    size_t allocated;
    Tensor(const std::vector<int64_t>& shape, aclDataType dtype, size_t size,
           const std::vector<uint8_t>& raw) : bytes(size), allocated(size + 128)
    {
        Check(aclrtMalloc(&allocation, allocated, ACL_MEM_MALLOC_HUGE_FIRST));
        std::vector<uint8_t> init(allocated, 0xab);
        if (!raw.empty()) std::copy(raw.begin(), raw.end(), init.begin() + 64);
        Check(aclrtMemcpy(allocation, allocated, init.data(), allocated, ACL_MEMCPY_HOST_TO_DEVICE));
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i)
            strides[i] = strides[i + 1] * shape[i + 1];
        tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                 shape.data(), shape.size(), static_cast<uint8_t*>(allocation) + 64);
        Require(tensor != nullptr, "aclCreateTensor failed");
    }
    ~Tensor()
    {
        if (tensor) aclDestroyTensor(tensor);
        if (allocation) aclrtFree(allocation);
    }
    std::vector<uint8_t> Read() const
    {
        std::vector<uint8_t> host(allocated);
        Check(aclrtMemcpy(host.data(), host.size(), allocation, allocated, ACL_MEMCPY_DEVICE_TO_HOST));
        for (size_t i = 0; i < 64; ++i)
            Require(host[i] == 0xab && host[64 + bytes + i] == 0xab, "Device guard corrupted");
        return std::vector<uint8_t>(host.begin() + 64, host.begin() + 64 + bytes);
    }
};
} // namespace

int main(int argc, char** argv)
{
    try {
        Require(argc >= 2, "Usage: aclnn_runner CASE_DIR [DEVICE]");
        const std::string root = argv[1];
        std::ifstream descriptor(root + "/descriptor.txt");
        int dtype, elemSize, rank, shapeRank, transposeFirst;
        Require(static_cast<bool>(descriptor >> dtype >> elemSize >> rank >> shapeRank >> transposeFirst),
                "Bad descriptor header");
        const auto xShape = ReadLine(descriptor, rank);
        const auto perm = ReadLine(descriptor, rank);
        const auto shape = ReadLine(descriptor, shapeRank);
        const auto outputShape = ReadLine(descriptor, transposeFirst ? shapeRank : rank);
        const size_t bytes = static_cast<size_t>(Product(xShape) * elemSize);
        Runtime runtime(argc > 2 ? std::stoi(argv[2]) : 0);
        Tensor input(xShape, static_cast<aclDataType>(dtype), bytes, ReadBytes(root + "/input.bin", bytes));
        Tensor output(outputShape, static_cast<aclDataType>(dtype), bytes, {});
        aclIntArray* permArray = aclCreateIntArray(perm.data(), perm.size());
        aclIntArray* shapeArray = aclCreateIntArray(shape.data(), shape.size());
        Require(permArray != nullptr && shapeArray != nullptr, "aclCreateIntArray failed");
        uint64_t workspaceBytes = 0;
        aclOpExecutor* executor = nullptr;
        Check(aclnnConfusionTransposeDGetWorkspaceSize(input.tensor, permArray, shapeArray,
                transposeFirst != 0, output.tensor, &workspaceBytes, &executor));
        void* workspace = nullptr;
        if (workspaceBytes) Check(aclrtMalloc(&workspace, workspaceBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        Check(aclnnConfusionTransposeD(workspace, workspaceBytes, executor, runtime.stream));
        Check(aclrtSynchronizeStream(runtime.stream));
        const auto actual = output.Read();
        input.Read();
        std::ofstream file(root + "/output.bin", std::ios::binary);
        file.write(reinterpret_cast<const char*>(actual.data()), actual.size());
        if (workspace) aclrtFree(workspace);
        aclDestroyIntArray(permArray);
        aclDestroyIntArray(shapeArray);
        std::cout << "NPU_RUN guard=PASS bytes=" << bytes << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
