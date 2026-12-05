# ConfusionTransposeD Design

## Semantics

- `transpose_first=true`: materialize `permute(x, perm)`, then reshape its continuous result to `shape`.
- `transpose_first=false`: reinterpret `x` as `shape`, then materialize that tensor with axes ordered by `perm`.

The first branch outputs the resolved `shape`. The second outputs
`shape[perm[0]], ..., shape[perm[n-1]]`.

## Host validation

The shared host helper checks a rank limit of eight, a complete permutation, at most one `-1`,
element-count equality, nonnegative resolved dimensions, and signed 64-bit multiplication overflow.
Tiling additionally checks the ND format, supported element width, matching input/output dtype, AIV
core count, UB size, and the inferred output shape.

## Address model

For `transpose_first=true`, the logical output axes are `x.shape[perm[i]]` and their input strides are
`xStride[perm[i]]`. For `false`, the base dimensions are the resolved reshape dimensions, so the axes
are `shape[perm[i]]` and their input strides are `shapeStride[perm[i]]`.

Adjacent output axes are merged when their input strides are also contiguous. A contiguous merged
suffix with input stride one becomes `innerNum`; all preceding merged axes are stored as
`axisSize[]/axisInStride[]`. If the complete mapping merges to one stride-one axis, the operation is a
pure copy.

Example: input `[2,3,4,5]`, permutation `[0,2,1,3]` gives axes `[2,4,3,5]` and input strides
`[60,5,20,1]`. The contiguous suffix is five elements, leaving loop axes `(2,60),(4,5),(3,20)`.

## Kernel

The kernel is dtype-independent and selects an unsigned 1-, 2-, or 4-byte view. Eight-byte values use
two 4-byte words. Pure copies divide the linear element range across AIV cores. General transposes
divide output rows across cores, reconstruct each source row offset from the merged axis table, and
copy its contiguous suffix. `DataCopyPad` is used with the exact valid byte count, including tails, so
no output padding is written. Rows larger than the UB are split into bounded chunks.

This version prioritizes generalized correctness. The tiling records S0/S1/S2/S3 path information and
batching opportunities, but the current general kernel uses the exact-row fallback instead of a tuned
multi-row S1/S2 implementation. Performance against the built-in TBE operator must therefore be
measured on the target Ascend 910B before making a 95% claim.

