#include "confusion_transpose_d.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(KERNEL_TASK_TYPE_DEFAULT)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, tilingData, tiling);
    if constexpr (schMode == CONFUSIONTRANSPOSED_TPL_SCH_MODE_0 ||
                  schMode == CONFUSIONTRANSPOSED_TPL_SCH_MODE_1) {
        if (tilingData.elemSize % 4 == 0) {
            NsConfusionTransposeD::ConfusionTransposeD<uint32_t> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else if (tilingData.elemSize == 2) {
            NsConfusionTransposeD::ConfusionTransposeD<uint16_t> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else {
            NsConfusionTransposeD::ConfusionTransposeD<uint8_t> op;
            op.Init(x, y, &tilingData);
            op.Process();
        }
    }
}
