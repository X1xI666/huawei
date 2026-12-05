# Self-check Report

## Current status

The operator was built and executed on CANN 9.0.0 / Ascend910B4 in AtomGit Notebook on 2026-12-05.

Completed offline checks:

| Check | Result |
|---|---:|
| Reference/host-plan model | 1090 legal cases passed |
| Invalid attribute model cases | 4 rejected |
| Real kernel class through bounds-checked portable API | 3842 cases passed |
| CANN 9.0.0 build | passed |
| Official NPU example | 120/120 values, `PASSED` |
| NPU smoke matrix | 165/165 cases passed |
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

Observed success markers were a generated aarch64 `.run` package, `mismatched=0/120` and `PASSED` from
the official example, and `NPU 165/165 PASS` from the smoke matrix. The full 605-case matrix remains an
optional extended validation run.

## Coverage and risks

- Covered attributes include both operation orders, identity/reverse/swap permutations, ranks 1-8,
  merged/split/`-1` reshape dimensions, aligned and unaligned rows, small rows, and prime element counts.
- All 11 declared dtypes are generated, with NaN/Inf/signed-zero bit patterns included for floating
  types and bit-exact output comparison.
- Each NPU output allocation has 64-byte guards on both sides.
- The four host/kernel GoogleTest additions have not yet been compiled against the Notebook's CANN UT
  libraries.
- No TBE/Ascend C timing has been measured. The 95% performance requirement is not claimed.

