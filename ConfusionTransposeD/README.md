# ConfusionTransposeD Ascend C Operator

Generalized Ascend C implementation for CANN 9.0.0 / Ascend 910B. It supports ND tensors, both
`transpose_first` branches, one inferred reshape dimension, and all 11 dtypes declared by the supplied
operator definition.

Verified on CANN 9.0.0 / Ascend910B4: the official example passed with `mismatched=0/120`, and the
11-dtype smoke matrix passed `165/165` cases with output guard checks enabled.

## Build and run

```bash
source /opt/atomgit/Ascend/cann/set_env.sh
bash tools/probe_env.sh
bash build.sh --make_clean
bash build.sh -j8
DEVICE_ID=0 bash build.sh -j8 -e
bash tools/run_matrix.sh smoke
```

The smoke matrix contains 165 NPU cases across every supported dtype. After it passes, run the 605-case
matrix with `bash tools/run_matrix.sh full`. Generated inputs, binaries, logs, and build outputs are
excluded from Git.

Implementation details are in `docs/design.md`; commands, completed offline checks, and unverified NPU
items are recorded in `docs/selfcheck.md`.
