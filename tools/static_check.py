#!/usr/bin/env python3
"""Cheap source checks; not a substitute for compiling against CANN."""
import argparse
import ast
import hashlib
from pathlib import Path
import re
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', type=Path, help='Original code/ folder, for protected-file hash checks')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    errors = []
    sources = list((root / 'op_host').glob('*.cpp')) + list((root / 'op_kernel').glob('*.[ch]*'))
    for path in sources:
        text = path.read_text(encoding='utf-8')
        if re.search(r'\bTODO\b', text):
            errors.append(f'{path.relative_to(root)}: unfinished marker')
        if path.parent.name == 'op_kernel' and re.search(r'\b(?:printf|OP_LOG\w*)\s*\(', text):
            errors.append(f'{path.relative_to(root)}: kernel logging')
    for path in (root / 'tools').glob('*.py'):
        try:
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        except SyntaxError as error:
            errors.append(str(error))
    protected = ['build.sh', 'CMakeLists.txt', 'op_host/CMakeLists.txt', 'op_kernel/CMakeLists.txt',
                 'op_host/concat_d_def.cpp', 'samples/reference.py', 'samples/sample.py', 'samples/case.json']
    protected += [str(p.relative_to(root)) for p in (root / 'examples').rglob('*') if p.is_file()]
    if args.template:
        for name in protected:
            actual = hashlib.sha256((root / name).read_bytes()).digest()
            original = hashlib.sha256((args.template / name).read_bytes()).digest()
            if actual != original:
                errors.append(f'Protected file changed: {name}')
        print(f'Protected-file SHA256 comparisons: {len(protected)}')
    print('\n'.join(errors) if errors else 'PASS: static source checks')
    return bool(errors)


if __name__ == '__main__':
    sys.exit(main())
