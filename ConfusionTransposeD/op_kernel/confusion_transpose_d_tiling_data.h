/*!
 * \file confusion_transpose_d_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

constexpr int64_t CTD_MAX_AXIS = 8;
constexpr int64_t CTD_BUFFER_NUM = 2;

struct ConfusionTransposeDTilingData {
    int64_t elemSize = 0;
    int64_t totalNum = 0;
    int64_t totalBytes = 0;
    int64_t totalRows = 0;
    int64_t innerNum = 1;
    int64_t usedCores = 1;
    int64_t rowsPerCore = 0;
    int64_t axisNum = 0;
    int64_t ubBytes = 0;
    int64_t ubRows = 1;
    int64_t batchRows = 1;
    int64_t isPureCopy = 0;
    int64_t path = 0;
    int64_t axisSize[CTD_MAX_AXIS] = {0};
    int64_t axisInStride[CTD_MAX_AXIS] = {0};
};
#endif
