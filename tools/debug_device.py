#!/usr/bin/env python3
"""Temporary 32-byte official-sample device probe; NEVER an operator accuracy test."""
import argparse
from pathlib import Path

ANCHOR = '    GET_TILING_DATA_WITH_STRUCT(ConcatDTilingData, tilingData, tiling);'
MARKER = '// CONCATD_DEVICE_PROBE'
PROBE = r'''
    // CONCATD_DEVICE_PROBE: diagnostic words replace the official 32-byte output.
    if (AscendC::GetBlockIdx() == 0) {
        AscendC::TPipe probePipe;
        AscendC::TQue<AscendC::QuePosition::VECOUT, 1> probeQueue;
        probePipe.InitBuffer(probeQueue, 1, 32);
        auto words = probeQueue.AllocTensor<uint32_t>();
        AscendC::ListTensorDesc inputList;
        inputList.Init(input_values);
        words.SetValue(0, 0x43415444U);
        words.SetValue(1, schMode);
        words.SetValue(2, static_cast<uint32_t>(tilingData.inputNum));
        words.SetValue(3, static_cast<uint32_t>(tilingData.totalBytes));
        words.SetValue(4, static_cast<uint32_t>(tilingData.coreBytes));
        words.SetValue(5, static_cast<uint32_t>(tilingData.elemSize));
        words.SetValue(6, inputList.GetSize());
        words.SetValue(7, static_cast<uint32_t>(*reinterpret_cast<__gm__ uint64_t*>(input_values)));
        const auto event = probePipe.FetchEventID(AscendC::HardEvent::S_MTE3);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(event);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(event);
        probeQueue.EnQue(words);
        words = probeQueue.DeQue<uint32_t>();
        AscendC::GlobalTensor<uint32_t> probeOutput;
        probeOutput.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(output_data));
        AscendC::DataCopy(probeOutput, words, 8);
        probeQueue.FreeTensor(words);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    return;
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--remove', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    path = root / 'op_kernel' / 'concat_d.cpp'
    backup = path.with_name('concat_d.cpp.before-device-probe')
    raw = path.read_bytes()
    source = raw.decode('utf-8')
    if args.remove:
        if MARKER not in source:
            raise SystemExit('Probe not active; no files changed.')
        if not backup.exists():
            raise SystemExit('Backup missing; no files changed.')
        original = backup.read_bytes()
        expected = original.decode('utf-8').replace(ANCHOR, ANCHOR + PROBE, 1)
        if source != expected:
            raise SystemExit('Source edited after probe injection; refusing to overwrite.')
        path.write_bytes(original)
        print('Original kernel restored; rebuild before correctness testing.')
    else:
        if MARKER in source:
            raise SystemExit('Probe already active; do not use it for correctness/performance tests.')
        if source.count(ANCHOR) != 1:
            raise SystemExit('Unexpected kernel source layout; no files changed.')
        if backup.exists() and backup.read_bytes() != raw:
            raise SystemExit('A different backup already exists; no files changed.')
        if not backup.exists():
            backup.write_bytes(raw)
        path.write_text(source.replace(ANCHOR, ANCHOR + PROBE, 1), encoding='utf-8')
        print('Probe enabled ONLY for examples/run.sh (32-byte output).')
        print('Sample comparison MUST FAIL: output contains diagnostic uint32 words, not concatenated floats.')


if __name__ == '__main__':
    main()
