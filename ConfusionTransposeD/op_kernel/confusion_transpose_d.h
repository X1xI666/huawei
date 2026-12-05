#ifndef CONFUSIONTRANSPOSED_H
#define CONFUSIONTRANSPOSED_H

#include "kernel_operator.h"
#include "confusion_transpose_d_tiling_data.h"

namespace NsConfusionTransposeD {
using namespace AscendC;

template <typename T>
class ConfusionTransposeD {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData* tiling)
    {
        t_ = tiling;
        if (t_ == nullptr || t_->totalNum <= 0 || t_->ubBytes < 32) return;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        pipe_.InitBuffer(queue_, CTD_BUFFER_NUM, t_->ubBytes);
        const int64_t core = static_cast<int64_t>(GetBlockIdx());
        if (t_->isPureCopy) {
            const int64_t perCore = (t_->totalNum + t_->usedCores - 1) / t_->usedCores;
            begin_ = Min(t_->totalNum, core * perCore);
            end_ = Min(t_->totalNum, begin_ + perCore);
        } else {
            begin_ = Min(t_->totalRows, core * t_->rowsPerCore);
            end_ = Min(t_->totalRows, begin_ + t_->rowsPerCore);
        }
        ready_ = begin_ < end_;
    }

    __aicore__ inline void Process()
    {
        if (!ready_) return;
        if (t_->isPureCopy) {
            CopySpan(begin_, begin_, end_ - begin_);
            return;
        }
        for (int64_t row = begin_; row < end_; ++row) {
            CopySpan(SourceRow(row), row * t_->innerNum, t_->innerNum);
        }
    }

private:
    __aicore__ inline int64_t Min(int64_t a, int64_t b) const { return a < b ? a : b; }

    __aicore__ inline int64_t SourceRow(int64_t row) const
    {
        int64_t remaining = row;
        int64_t source = 0;
        for (int64_t axis = t_->axisNum - 1; axis >= 0; --axis) {
            const int64_t coordinate = remaining % t_->axisSize[axis];
            remaining /= t_->axisSize[axis];
            source += coordinate * t_->axisInStride[axis];
        }
        return source;
    }

    __aicore__ inline void CopySpan(int64_t source, int64_t destination, int64_t elements)
    {
        const int64_t wordsPerElement = t_->elemSize / static_cast<int64_t>(sizeof(T));
        source *= wordsPerElement;
        destination *= wordsPerElement;
        elements *= wordsPerElement;
        const int64_t capacity = t_->ubBytes / static_cast<int64_t>(sizeof(T));
        while (elements > 0) {
            const int64_t count = Min(capacity, elements);
            LocalTensor<T> local = queue_.template AllocTensor<T>();
            const DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            const DataCopyPadExtParams<T> padding{false, 0, 0, 0};
            DataCopyPad(local, input_[source], params, padding);
            queue_.EnQue(local);
            local = queue_.template DeQue<T>();
            DataCopyPad(output_[destination], local, params);
            queue_.FreeTensor(local);
            source += count;
            destination += count;
            elements -= count;
        }
    }

    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, CTD_BUFFER_NUM> queue_;
    GlobalTensor<T> input_;
    GlobalTensor<T> output_;
    const ConfusionTransposeDTilingData* t_ = nullptr;
    int64_t begin_ = 0;
    int64_t end_ = 0;
    bool ready_ = false;
};
} // namespace NsConfusionTransposeD
#endif
