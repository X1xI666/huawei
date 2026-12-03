#ifndef PORTABLE_LIST_TENSOR_H
#define PORTABLE_LIST_TENSOR_H
#include "kernel_operator.h"
namespace AscendC {
inline int64_t listSizeOverride = -1;
class ListTensorDesc {
public:
    void Init(void* raw)
    {
        auto* words = static_cast<uint64_t*>(raw);
        ptrs_ = words + words[0] / 8;
        const uint64_t rank = words[1] & 0xffffffffULL;
        count_ = words[1] >> 32;
        if (count_ == 0) count_ = (ptrs_[-static_cast<int64_t>(1 + rank)] >> 32) + 1;
    }
    uint32_t GetSize() { return listSizeOverride < 0 ? count_ : static_cast<uint32_t>(listSizeOverride); }
    template<class T> T* GetDataPtr(uint32_t i)
    {
        if (i >= GetSize()) throw std::runtime_error("List pointer index out of bounds");
        return reinterpret_cast<T*>(ptrs_[i]);
    }
private:
    uint64_t* ptrs_ = nullptr;
    uint32_t count_ = 0;
};
} // namespace AscendC
#endif
