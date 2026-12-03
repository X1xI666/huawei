#!/usr/bin/env python3
"""Temporarily trace real host tiling during a CANN run; --remove restores the source."""
import argparse
from pathlib import Path

BEGIN = '    // CONCATD_HOST_DIAGNOSTIC_BEGIN\n'
END = '    // CONCATD_HOST_DIAGNOSTIC_END\n'
TRACE = BEGIN + '''    std::fprintf(stderr,
        "[CONCATD_DIAG] N=%lld elem=%lld total=%lld core=%lld ub=%lld mode=%lld first=%lld second=%lld\\n",
        static_cast<long long>(t->inputNum), static_cast<long long>(t->elemSize),
        static_cast<long long>(t->totalBytes), static_cast<long long>(t->coreBytes),
        static_cast<long long>(t->ubBytes), static_cast<long long>(t->mode),
        static_cast<long long>(t->concatSizes[0]), static_cast<long long>(t->concatSizes[1]));
''' + END


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--remove', action='store_true')
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / 'op_host' / 'concat_d_tiling.cpp'
    source = path.read_text(encoding='utf-8')
    if args.remove:
        if BEGIN in source:
            start = source.index(BEGIN)
            end = source.index(END, start) + len(END)
            source = source[:start] + source[end:]
            source = source.replace('#include <cstdio> // CONCATD_HOST_DIAGNOSTIC_INCLUDE\n', '')
            path.write_text(source, encoding='utf-8')
        print('Host tiling diagnostics removed; rebuild before running again.')
    elif BEGIN in source:
        print('Host tiling diagnostics already enabled.')
    else:
        anchor = '    context->SetBlockDim(t->usedCores);'
        if source.count(anchor) != 1:
            raise SystemExit('Unexpected source layout; no change made.')
        source = '#include <cstdio> // CONCATD_HOST_DIAGNOSTIC_INCLUDE\n' + source.replace(anchor, TRACE + anchor)
        path.write_text(source, encoding='utf-8')
        print('Host tiling diagnostics enabled; rebuild, then run the sample.')


if __name__ == '__main__':
    main()
