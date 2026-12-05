# Self-check Report

## Current status

Target environment is CANN 9.0.0 on Ascend 910B. Windows-side validation cannot compile or execute an
Ascend C kernel, so NPU build and performance results remain pending until the AtomGit Notebook run.

Completed offline checks:

| Check | Result |
|---|---:|
| Reference/host-plan model | 1090 legal cases passed |
| Invalid attribute model cases | 4 rejected |
| Real kernel class through bounds-checked portable API | 3842 cases passed |
| Generated smoke matrix | 165 cases, 11 dtypes |
| Generated full matrix | 605 cases, 11 dtypes |
| Static source scan | no TODO or kernel logging |

The portable runner includes output bounds checking and found an eight-byte dtype addressing issue
during development; the implementation now scales source, destination, and copy length by the number
of 32-bit words for `int64` and `uint64`.

## AtomGit Notebook commands

```bash
cd /opt/atomgit/ConfusionTransposeD
source /opt/atomgit/Ascend/cann/set_env.sh
bash tools/probe_env.sh
bash build.sh --make_clean
bash build.sh -j8
DEVICE_ID=0 bash build.sh -j8 -e
bash tools/run_matrix.sh smoke
```

Expected success markers are a generated `.run` package, `PASSED` from the official example, and
`NPU 165/165 PASS` from the smoke matrix. Run `bash tools/run_matrix.sh full` after smoke succeeds.

## Coverage and risks

- Covered attributes include both operation orders, identity/reverse/swap permutations, ranks 1-8,
  merged/split/`-1` reshape dimensions, aligned and unaligned rows, small rows, and prime element counts.
- All 11 declared dtypes are generated, with NaN/Inf/signed-zero bit patterns included for floating
  types and bit-exact output comparison.
- Each NPU output allocation has 64-byte guards on both sides.
- CANN 9.0.0 compilation and the ACLNN matrix have not yet been observed on this machine.
- The four host/kernel GoogleTest additions have not yet been compiled against the Notebook's CANN UT
  libraries.
- No TBE/Ascend C timing has been measured. The 95% performance requirement is not claimed.

