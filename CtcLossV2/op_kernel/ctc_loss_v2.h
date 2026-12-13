#ifndef CTCLOSSV2_H
#define CTCLOSSV2_H
#include <math.h>
#include "kernel_operator.h"
#include "ctc_loss_v2_tiling_data.h"
namespace NsCtcLossV2 {
using namespace AscendC;

template <typename IndexT>
class CtcLossV2 {
public:
    __aicore__ inline void Init(GM_ADDR logProbs, GM_ADDR targets, GM_ADDR inputLengths,
        GM_ADDR targetLengths, GM_ADDR loss, GM_ADDR alpha, const CtcLossV2TilingData* tiling)
    {
        t_ = tiling;
        lp_ = reinterpret_cast<__gm__ float*>(logProbs);
        targets_ = reinterpret_cast<__gm__ IndexT*>(targets);
        inputLengths_ = reinterpret_cast<__gm__ IndexT*>(inputLengths);
        targetLengths_ = reinterpret_cast<__gm__ IndexT*>(targetLengths);
        loss_ = reinterpret_cast<__gm__ float*>(loss);
        alpha_ = reinterpret_cast<__gm__ float*>(alpha);
        if (t_ != nullptr && t_->up > 0) {
            pipe_.InitBuffer(rows_, static_cast<uint32_t>(2 * t_->up * sizeof(float)));
            pipe_.InitBuffer(mathIn_, 8 * sizeof(float));
            pipe_.InitBuffer(mathOut_, 8 * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        if (t_ == nullptr || GetBlockIdx() != 0) return;
        LocalTensor<float> rows = rows_.template Get<float>();
        LocalTensor<float> mathIn = mathIn_.template Get<float>();
        LocalTensor<float> mathOut = mathOut_.template Get<float>();
        for (int64_t i = 0; i < t_->alphaSize; ++i) alpha_[i] = 0.0f;
        for (int64_t n = 0; n < t_->n; ++n) RunSample(rows, mathIn, mathOut, n);
    }

private:
    __aicore__ inline IndexT Target(int64_t n, int64_t k) const { return targets_[n * t_->s + k]; }

    __aicore__ inline int64_t TraceValue(int64_t n, int64_t length, int64_t slot, bool wantStart) const
    {
        if (slot < 0) return 0;
        int64_t counter = 1;
        if (wantStart && slot == 0) return 1;
        if (length >= 1) {
            for (int64_t i = 1; i < length; ++i) {
                const bool same = Target(n, i - 1) == Target(n, i);
                if (same) {
                    if (wantStart && (slot == counter || slot == counter + 1)) return 1;
                    if (!wantStart && (slot == counter - 1 || slot == counter)) return 1;
                    counter += 2;
                } else {
                    if (wantStart && slot == counter) return 2;
                    if (!wantStart && slot == counter - 1) return 2;
                    counter += 1;
                }
            }
        }
        if (!wantStart && slot == counter - 1) return 1;
        return 0;
    }

    __aicore__ inline int64_t Repeats(int64_t n, int64_t length) const
    {
        int64_t repeats = 0;
        for (int64_t i = 1; i < length; ++i) if (Target(n, i - 1) == Target(n, i)) ++repeats;
        return repeats;
    }

    __aicore__ inline float LogAdd3(LocalTensor<float>& mathIn, LocalTensor<float>& mathOut,
        float l1, float l2, float l3) const
    {
        float m = l1;
        if (l2 > m) m = l2;
        if (l3 > m) m = l3;
        mathIn.SetValue(0, l1 - m);
        mathIn.SetValue(1, l2 - m);
        mathIn.SetValue(2, l3 - m);
        Exp(mathOut, mathIn, 3);
        const float sum = mathOut.GetValue(0) + mathOut.GetValue(1) + mathOut.GetValue(2);
        mathIn.SetValue(0, sum);
        Ln(mathOut, mathIn, 1);
        return mathOut.GetValue(0) + m;
    }

    __aicore__ inline float LossFrom(LocalTensor<float>& mathIn, LocalTensor<float>& mathOut,
        float a, float b) const
    {
        float mx, u0, u1;
        const float negInf = -INFINITY;
        if (a > b) { mx = a; u0 = 0.0f; u1 = b - a; }
        else if (a == negInf && b == negInf) { mx = 0.0f; u0 = a; u1 = b; }
        else { mx = b; u0 = a - b; u1 = 0.0f; }
        mathIn.SetValue(0, u0);
        mathIn.SetValue(1, u1);
        Exp(mathOut, mathIn, 2);
        mathIn.SetValue(0, mathOut.GetValue(0) + mathOut.GetValue(1));
        Ln(mathOut, mathIn, 1);
        const float val = -mathOut.GetValue(0) - mx;
        const bool isNan = !(val <= 3.4e38f) && !(val > 3.4e38f);
        if ((val < INFINITY) || t_->zeroInfinity == 0 || isNan) return val;
        return 0.0f;
    }

    __aicore__ inline void WriteRow(LocalTensor<float>& rows, int64_t rowOffset, int64_t n, int64_t r)
    {
        const int64_t off = n * t_->baseStride + r * t_->u;
        if (off >= t_->alphaSize) return;
        int64_t take = t_->u;
        if (off + take > t_->alphaSize) take = t_->alphaSize - off;
        for (int64_t i = 0; i < take; ++i) alpha_[off + i] = rows.GetValue(rowOffset + i);
    }

    __aicore__ inline void RunSample(LocalTensor<float>& rows, LocalTensor<float>& mathIn,
        LocalTensor<float>& mathOut, int64_t n)
    {
        const int64_t ti = static_cast<int64_t>(inputLengths_[n]);
        const int64_t si = static_cast<int64_t>(targetLengths_[n]);
        if (ti < si || ti <= 0) {
            loss_[n] = t_->zeroInfinity != 0 ? 0.0f : INFINITY;
            return;
        }
        const float negInf = -INFINITY;
        int64_t dst = 0;
        int64_t src = t_->up;
        for (int64_t i = 0; i < 2 * t_->up; ++i) rows.SetValue(i, negInf);
        rows.SetValue(dst, lp_[n * t_->c + t_->blank]);
        const int64_t first = static_cast<int64_t>(Target(n, 0));
        rows.SetValue(dst + 1, lp_[n * t_->c + (first >= 0 ? first : t_->blank)]);
        const int64_t repeats = Repeats(n, si);
        int64_t start = repeats < ti - si ? 0 : 1;
        int64_t end = 2;
        for (int64_t time = 1; time < ti; ++time) {
            for (int64_t i = 0; i < t_->up; ++i) rows.SetValue(src + i, negInf);
            const int64_t remain = si + repeats - ti + time;
            if (remain >= 0) start += TraceValue(n, si, remain, true);
            int64_t loop = start;
            if (time <= si + repeats) end += TraceValue(n, si, time - 1, false);
            if (end > t_->u) end = t_->u;
            if (loop == 0) {
                rows.SetValue(src, rows.GetValue(dst) + lp_[(time * t_->n + n) * t_->c + t_->blank]);
                loop = 1;
            }
            for (int64_t state = loop; state < end; ++state) {
                const int64_t rawClass = state % 2 == 0 ? t_->blank : static_cast<int64_t>(Target(n, state / 2));
                const int64_t cls = rawClass >= 0 ? rawClass : 0;
                const float l1 = rows.GetValue(dst + state);
                const float l2 = rows.GetValue(dst + state - 1);
                float l3 = negInf;
                if ((state & 1) != 0 && state != 1 &&
                    Target(n, state / 2) != Target(n, state / 2 - 1)) l3 = rows.GetValue(dst + state - 2);
                const float clp = lp_[(time * t_->n + n) * t_->c + cls];
                rows.SetValue(src + state, LogAdd3(mathIn, mathOut, l1, l2, l3) + clp);
            }
            WriteRow(rows, dst, n, time - 1);
            const int64_t swap = dst; dst = src; src = swap;
        }
        WriteRow(rows, dst, n, ti - 1);
        const float a = rows.GetValue(dst + 2 * si);
        const float b = si > 0 ? rows.GetValue(dst + 2 * si - 1) : negInf;
        loss_[n] = LossFrom(mathIn, mathOut, a, b);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> rows_;
    TBuf<TPosition::VECCALC> mathIn_;
    TBuf<TPosition::VECCALC> mathOut_;
    __gm__ float* lp_ = nullptr;
    __gm__ IndexT* targets_ = nullptr;
    __gm__ IndexT* inputLengths_ = nullptr;
    __gm__ IndexT* targetLengths_ = nullptr;
    __gm__ float* loss_ = nullptr;
    __gm__ float* alpha_ = nullptr;
    const CtcLossV2TilingData* t_ = nullptr;
};
}
#endif
