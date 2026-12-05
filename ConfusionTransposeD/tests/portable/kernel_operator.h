#ifndef PORTABLE_KERNEL_OPERATOR_H
#define PORTABLE_KERNEL_OPERATOR_H
// A synchronous, bounds-checked DMA model. This is NOT the CANN compiler or simulator.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>
#include <vector>
#define __aicore__
#define __gm__
using GM_ADDR = uint8_t*;

namespace AscendC {
inline uint32_t blockIndex = 0;
inline uint32_t GetBlockIdx() { return blockIndex; }
enum class QuePosition { VECIN, VECOUT };
enum class HardEvent { MTE3_S, MTE2_S, S_MTE2, S_MTE3 };
template<HardEvent> void SetFlag(int) {}
template<HardEvent> void WaitFlag(int) {}
struct Range { const uint8_t* ptr; size_t bytes; };
inline std::vector<Range> ranges;
inline void CheckGm(const void* ptr, size_t bytes)
{
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    for (const auto& r : ranges) {
        const uintptr_t start = reinterpret_cast<uintptr_t>(r.ptr);
        if (p >= start && p - start <= r.bytes && bytes <= r.bytes - (p - start)) return;
    }
    throw std::runtime_error("GM access outside a logical tensor");
}
template<class T> class GlobalTensor {
public:
    void SetGlobalBuffer(T* p) { p_ = p; }
    GlobalTensor operator[](int64_t offset) const { GlobalTensor r; r.p_ = p_ + offset; return r; }
    T* GetPhyAddr() const { return p_; }
private:
    T* p_ = nullptr;
};
template<class T> class LocalTensor {
public:
    std::shared_ptr<std::vector<uint64_t>> memory;
    size_t capacity = 0;
    T* Ptr() const { return reinterpret_cast<T*>(memory->data()); }
    void Check(size_t offset, size_t bytes) const
    {
        if (offset > capacity || bytes > capacity - offset) throw std::runtime_error("UB access outside buffer");
    }
    void SetValue(size_t i, T v) { Check(i * sizeof(T), sizeof(T)); Ptr()[i] = v; }
    T GetValue(size_t i) const { Check(i * sizeof(T), sizeof(T)); return Ptr()[i]; }
};
template<QuePosition, QuePosition, int64_t Depth> class TQueBind {
public:
    uint32_t bytes = 0;
    int live = 0;
    template<class T> LocalTensor<T> AllocTensor()
    {
        if (++live > Depth || bytes == 0) throw std::runtime_error("Invalid queue allocation");
        LocalTensor<T> t; t.memory = std::make_shared<std::vector<uint64_t>>((bytes + 7) / 8);
        t.capacity = bytes;
        return t;
    }
    template<class T> void EnQue(const LocalTensor<T>& t) { pending_.push_back(t.memory); }
    template<class T> LocalTensor<T> DeQue()
    {
        if (pending_.empty()) throw std::runtime_error("Empty queue");
        LocalTensor<T> t; t.memory = pending_.front(); t.capacity = bytes;
        pending_.pop_front(); return t;
    }
    template<class T> void FreeTensor(LocalTensor<T>& t) { --live; t.memory.reset(); }
private:
    std::deque<std::shared_ptr<std::vector<uint64_t>>> pending_;
};
template<QuePosition P, int64_t D> using TQue = TQueBind<P, P, D>;
class TPipe {
public:
    template<class Q> void InitBuffer(Q& queue, int64_t count, int64_t bytes)
    {
        if (count != 2 || bytes <= 0 || bytes % 32) throw std::runtime_error("Invalid InitBuffer");
        queue.bytes = bytes;
    }
    int FetchEventID(HardEvent) { return 0; }
};
struct DataCopyExtParams {
    uint16_t blockCount;
    uint32_t blockLen, srcStride, dstStride, rsv;
};
template<class T> struct DataCopyPadExtParams { bool isPad; uint8_t left, right; T value; };
template<class T> void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                 const DataCopyExtParams& p, const DataCopyPadExtParams<T>&)
{
    const size_t padded = (p.blockLen + 31) / 32 * 32;
    for (size_t b = 0; b < p.blockCount; ++b) {
        const auto* s = reinterpret_cast<const uint8_t*>(src.GetPhyAddr()) + b * (p.blockLen + p.srcStride);
        const size_t off = b * (padded + p.dstStride * 32);
        CheckGm(s, p.blockLen); dst.Check(off, padded);
        std::memcpy(reinterpret_cast<uint8_t*>(dst.Ptr()) + off, s, p.blockLen);
    }
}
template<class T> void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                                 const DataCopyExtParams& p)
{
    const size_t padded = (p.blockLen + 31) / 32 * 32;
    for (size_t b = 0; b < p.blockCount; ++b) {
        auto* d = reinterpret_cast<uint8_t*>(dst.GetPhyAddr()) + b * (p.blockLen + p.dstStride);
        const size_t off = b * (padded + p.srcStride * 32);
        CheckGm(d, p.blockLen); src.Check(off, p.blockLen);
        std::memcpy(d, reinterpret_cast<const uint8_t*>(src.Ptr()) + off, p.blockLen);
    }
}
template<class T> void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count)
{
    if (reinterpret_cast<uintptr_t>(src.GetPhyAddr()) % 32 || count * sizeof(T) % 32)
        throw std::runtime_error("Unaligned regular DMA");
    DataCopyPad(dst, src, DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0},
                DataCopyPadExtParams<T>{false, 0, 0, 0});
}
template<class T> void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count)
{
    if (reinterpret_cast<uintptr_t>(dst.GetPhyAddr()) % 32 || count * sizeof(T) % 32)
        throw std::runtime_error("Unaligned regular DMA");
    DataCopyPad(dst, src, DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0});
}
} // namespace AscendC
#endif
