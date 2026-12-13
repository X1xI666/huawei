# CtcLossV2 design

This implementation targets CANN 9.0.0 and Ascend910B. It follows the supplied
legacy TIK-compatible reference rather than a textbook CTC implementation.

The inferred outputs are `[N]` and `[N,T,2*S+1]`, where `S` is the
static targets width. The kernel reproduces the legacy state window, simultaneous
three-way log-add, repeated-label jump rule, negative-target handling, special
loss branches, true infinity/NaN behavior, and the aligned per-sample alpha base.

The legacy output width is data dependent in the reference, while graph shape
inference cannot read target-length tensor values. Official and validation cases
therefore require `target_lengths == S`, as the supplied official case does.
One AIV core is used deliberately so the N>1 shifted/overlapping legacy write
order is deterministic. This is a correctness-first implementation; no 95%
performance claim is made without an on-device benchmark.
