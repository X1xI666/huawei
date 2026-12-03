#ifndef CONCAT_D_H
#define CONCAT_D_H
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "concat_d_tiling_data.h"

namespace NsConcatD {
using namespace AscendC;

template<typename T, uint32_t Mode>
class ConcatD {
public:
    __aicore__ inline void Init(GM_ADDR inputs, GM_ADDR output, const ConcatDTilingData* tiling)
    {
        t_ = tiling;
        if (t_->totalBytes == 0 || t_->coreBytes <= 0) return;
        start_ = static_cast<int64_t>(GetBlockIdx()) * t_->coreBytes;
        if (start_ >= t_->totalBytes) return;
        end_ = start_ + Min(t_->coreBytes, t_->totalBytes - start_);
        list_.Init(inputs);
        rawDesc_ = reinterpret_cast<__gm__ uint64_t*>(inputs);
        // CANN 9.0.0 was observed to return GetSize()==1 for a two-input list.
        // Keep native pointer access when its count agrees. Otherwise validate the
        // complete descriptor shape area against host metadata before reading its table.
        manualPointers_ = list_.GetSize() != static_cast<uint32_t>(t_->inputNum);
        if ((manualPointers_ || t_->inputNum > CONCATD_MAX_INPUT) && !ValidateDescriptor()) return;
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        if (t_->inputNum <= CONCATD_MAX_INPUT) {
            for (int64_t i = 0; i < t_->inputNum; ++i) {
                if (t_->concatSizes[i] != 0) {
                    auto* ptr = DataPtr(i);
                    if (ptr == nullptr) return;
                    sources_[i].SetGlobalBuffer(ptr);
                }
            }
        }
        if constexpr (Mode == 1) {
            if (t_->mode != 1 || t_->inputNum > CONCATD_MAX_INPUT || t_->rowsPerTile < 1) return;
            pipe_.InitBuffer(rowIn_, CONCATD_BUFFER_NUM, t_->ubBytes);
            pipe_.InitBuffer(rowOut_, CONCATD_BUFFER_NUM, t_->ubBytes);
        } else {
            pipe_.InitBuffer(copyQueue_, CONCATD_BUFFER_NUM, t_->ubBytes);
        }
        ready_ = true;
    }

    __aicore__ inline void Process()
    {
        if (!ready_) return;
        if constexpr (Mode == 1) ProcessRows();
        else ProcessSegments();
    }

private:
    __aicore__ inline bool ValidateDescriptor()
    {
        const uint64_t offset = rawDesc_[0];
        descRank_ = rawDesc_[1] & 0xffffffffULL;
        if (t_->inputNum <= 0 || offset < 24 || offset % 8 != 0) return false;
        if (descRank_ == 0) {
            if (offset != 24 || rawDesc_[2] != 0xffffffffULL ||
                (t_->inputNum > CONCATD_MAX_INPUT && t_->uniformSize < 0)) return false;
        } else {
            const uint64_t shapeWords = offset / 8 - 1;
            const uint64_t stride = descRank_ + 1;
            if (descRank_ != static_cast<uint64_t>(t_->rank) || shapeWords % stride != 0 ||
                shapeWords / stride != static_cast<uint64_t>(t_->inputNum)) return false;
            int64_t concatSum = 0;
            for (int64_t i = 0; i < t_->inputNum; ++i) {
                if ((rawDesc_[1 + i * stride] & 0xffffffffULL) != descRank_) return false;
                const uint64_t c = rawDesc_[2 + i * stride + t_->concatDim];
                if (c > static_cast<uint64_t>(t_->concatLen - concatSum)) return false;
                if (i < CONCATD_MAX_INPUT &&
                    (c != static_cast<uint64_t>(t_->concatSizes[i]) ||
                     concatSum != t_->prefixSizes[i])) return false;
                concatSum += static_cast<int64_t>(c);
            }
            if (concatSum != t_->concatLen) return false;
        }
        pointerWords_ = offset / 8;
        return true;
    }

    __aicore__ inline __gm__ T* DataPtr(int64_t index)
    {
        if (index < 0 || index >= t_->inputNum) return nullptr;
        if (manualPointers_) return reinterpret_cast<__gm__ T*>(rawDesc_[pointerWords_ + index]);
        return list_.GetDataPtr<T>(static_cast<uint32_t>(index));
    }

    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    __aicore__ inline int64_t Size(int64_t i)
    {
        if (t_->inputNum <= CONCATD_MAX_INPUT) return t_->concatSizes[i];
        if (descRank_ == 0) return t_->uniformSize;
        return static_cast<int64_t>(rawDesc_[2 + i * (descRank_ + 1) + t_->concatDim]);
    }

    __aicore__ inline void Locate(int64_t rowByte, int64_t& index, int64_t& prefix)
    {
        const int64_t slice = t_->inner * t_->elemSize;
        if (t_->inputNum <= CONCATD_MAX_INPUT) {
            int64_t lo = 0;
            int64_t hi = t_->inputNum;
            while (lo < hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                if ((t_->prefixSizes[mid] + t_->concatSizes[mid]) * slice <= rowByte) lo = mid + 1;
                else hi = mid;
            }
            index = lo;
            if (index >= t_->inputNum) { prefix = 0; return; }
            prefix = t_->prefixSizes[index];
        } else {
            index = 0;
            prefix = 0;
            while (index < t_->inputNum && (prefix + Size(index)) * slice <= rowByte) {
                prefix += Size(index);
                ++index;
            }
        }
    }

    __aicore__ inline GlobalTensor<T> Source(int64_t index)
    {
        if (t_->inputNum <= CONCATD_MAX_INPUT) return sources_[index];
        GlobalTensor<T> result;
        result.SetGlobalBuffer(DataPtr(index));
        return result;
    }

    __aicore__ inline void CopySegment(const GlobalTensor<T>& src, int64_t srcByte,
                                      int64_t dstByte, int64_t bytes)
    {
        while (bytes > 0) {
            const int64_t len = Min(t_->ubBytes, bytes);
            auto local = copyQueue_.template AllocTensor<T>();
            const bool aligned = ((reinterpret_cast<uint64_t>(src.GetPhyAddr()) + srcByte) |
                                  (reinterpret_cast<uint64_t>(output_.GetPhyAddr()) + dstByte) | len) % 32 == 0;
            if (aligned) {
                DataCopy(local, src[srcByte / sizeof(T)], static_cast<uint32_t>(len / sizeof(T)));
            } else {
                const DataCopyExtParams p{1, static_cast<uint32_t>(len), 0, 0, 0};
                const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
                DataCopyPad(local, src[srcByte / sizeof(T)], p, pad);
            }
            copyQueue_.EnQue(local);
            local = copyQueue_.template DeQue<T>();
            if (aligned) {
                DataCopy(output_[dstByte / sizeof(T)], local, static_cast<uint32_t>(len / sizeof(T)));
            } else {
                const DataCopyExtParams p{1, static_cast<uint32_t>(len), 0, 0, 0};
                DataCopyPad(output_[dstByte / sizeof(T)], local, p);
            }
            copyQueue_.FreeTensor(local);
            srcByte += len;
            dstByte += len;
            bytes -= len;
        }
    }

    __aicore__ inline void ProcessSegments()
    {
        if (t_->inputNum == 1) {
            CopySegment(Source(0), start_, start_, end_ - start_);
            return;
        }
        const int64_t slice = t_->inner * t_->elemSize;
        int64_t cur = start_;
        while (cur < end_) {
            const int64_t row = cur / t_->rowBytes;
            const int64_t rowByte = cur % t_->rowBytes;
            int64_t index;
            int64_t prefix;
            Locate(rowByte, index, prefix);
            if (index >= t_->inputNum) return;
            const int64_t block = Size(index) * slice;
            const int64_t offset = rowByte - prefix * slice;
            const int64_t len = Min(block - offset, end_ - cur);
            CopySegment(Source(index), row * block + offset, cur, len);
            cur += len;
        }
    }

    __aicore__ inline void ProcessRows()
    {
        const int64_t rowEnd = end_ / t_->rowBytes;
        for (int64_t row = start_ / t_->rowBytes; row < rowEnd;) {
            const int64_t rows = Min(t_->rowsPerTile, rowEnd - row);
            auto assembled = rowOut_.template AllocTensor<T>();
            // The output queue normally fences V->MTE3. This path writes UB with S instead.
            const auto reuse = pipe_.FetchEventID(HardEvent::MTE3_S);
            SetFlag<HardEvent::MTE3_S>(reuse);
            WaitFlag<HardEvent::MTE3_S>(reuse);
            for (int64_t i = 0; i < t_->inputNum; ++i) {
                const int64_t bytes = t_->concatSizes[i] * t_->elemSize;
                if (bytes == 0) continue;
                const int64_t stride = ((bytes + 31) / 32) * (32 / sizeof(T));
                auto fragment = rowIn_.template AllocTensor<T>();
                const DataCopyExtParams p{static_cast<uint16_t>(rows), static_cast<uint32_t>(bytes), 0, 0, 0};
                const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
                DataCopyPad(fragment, sources_[i][row * bytes / sizeof(T)], p, pad);
                rowIn_.EnQue(fragment);
                fragment = rowIn_.template DeQue<T>();
                const auto read = pipe_.FetchEventID(HardEvent::MTE2_S);
                SetFlag<HardEvent::MTE2_S>(read);
                WaitFlag<HardEvent::MTE2_S>(read);
                for (int64_t r = 0; r < rows; ++r) {
                    const int64_t dst = (r * t_->rowBytes + t_->prefixSizes[i] * t_->elemSize) / sizeof(T);
                    for (int64_t k = 0; k < bytes / static_cast<int64_t>(sizeof(T)); ++k)
                        assembled.SetValue(dst + k, fragment.GetValue(r * stride + k));
                }
                const auto reuseIn = pipe_.FetchEventID(HardEvent::S_MTE2);
                SetFlag<HardEvent::S_MTE2>(reuseIn);
                WaitFlag<HardEvent::S_MTE2>(reuseIn);
                rowIn_.FreeTensor(fragment);
            }
            const auto written = pipe_.FetchEventID(HardEvent::S_MTE3);
            SetFlag<HardEvent::S_MTE3>(written);
            WaitFlag<HardEvent::S_MTE3>(written);
            rowOut_.EnQue(assembled);
            assembled = rowOut_.template DeQue<T>();
            const DataCopyExtParams p{1, static_cast<uint32_t>(rows * t_->rowBytes), 0, 0, 0};
            DataCopyPad(output_[row * t_->rowBytes / sizeof(T)], assembled, p);
            rowOut_.FreeTensor(assembled);
            row += rows;
        }
    }

    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, CONCATD_BUFFER_NUM> copyQueue_;
    TQue<QuePosition::VECIN, CONCATD_BUFFER_NUM> rowIn_;
    TQue<QuePosition::VECOUT, CONCATD_BUFFER_NUM> rowOut_;
    ListTensorDesc list_;
    GlobalTensor<T> sources_[CONCATD_MAX_INPUT];
    GlobalTensor<T> output_;
    __gm__ uint64_t* rawDesc_ = nullptr;
    const ConcatDTilingData* t_ = nullptr;
    int64_t start_ = 0;
    int64_t end_ = 0;
    uint64_t descRank_ = 0;
    uint64_t pointerWords_ = 0;
    bool manualPointers_ = false;
    bool ready_ = false;
};
} // namespace NsConcatD
#endif
