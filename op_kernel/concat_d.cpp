#include "concat_d.h"
#include "kernel_tiling/kernel_tiling.h"
#include "concat_d_tiling_key.h"

template<uint32_t schMode>
__global__ __aicore__ void concat_d(GM_ADDR input_values, GM_ADDR output_data, GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(KERNEL_TASK_TYPE_DEFAULT)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    REGISTER_TILING_DEFAULT(ConcatDTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConcatDTilingData, tilingData, tiling);
    // Integer views preserve every bit, including NaN payloads and full-width uint64 values.
    if constexpr (schMode == CONCATD_TPL_SCH_MODE_0 || schMode == CONCATD_TPL_SCH_MODE_1) {
        if (tilingData.elemSize % 4 == 0) {
            NsConcatD::ConcatD<uint32_t, schMode> op;
            op.Init(input_values, output_data, &tilingData);
            op.Process();
        } else if (tilingData.elemSize == 2) {
            NsConcatD::ConcatD<uint16_t, schMode> op;
            op.Init(input_values, output_data, &tilingData);
            op.Process();
        } else {
            NsConcatD::ConcatD<uint8_t, schMode> op;
            op.Init(input_values, output_data, &tilingData);
            op.Process();
        }
    }
}
