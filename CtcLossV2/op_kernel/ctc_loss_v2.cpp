#include "ctc_loss_v2.h"
#include "ctc_loss_v2_tiling_key.h"
enum class CtcLossV2TilingKey : uint32_t { INT64_MODE = 0, INT32_MODE = 1 };
template <uint32_t schMode>
__global__ __aicore__ void ctc_loss_v2(GM_ADDR log_probs, GM_ADDR targets, GM_ADDR input_lengths,
    GM_ADDR target_lengths, GM_ADDR neg_log_likelihood, GM_ADDR log_alpha, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(CtcLossV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(CtcLossV2TilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(CtcLossV2TilingKey::INT64_MODE)) {
        NsCtcLossV2::CtcLossV2<int64_t> op;
        op.Init(log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, &tilingData);
        op.Process();
    } else {
        NsCtcLossV2::CtcLossV2<int32_t> op;
        op.Init(log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, &tilingData);
        op.Process();
    }
}
