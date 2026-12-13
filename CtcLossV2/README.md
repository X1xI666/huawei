# CtcLossV2 Ascend C operator

Correctness-first implementation for CANN 9.0.0 / Ascend910B4, based on the
legacy behavior in samples/reference.py.

AtomGit Notebook commands:

    source /opt/atomgit/Ascend/cann-9.0.0/set_env.sh
    echo "$ASCEND_HOME_PATH"
    readlink -f "$(command -v bisheng)"
    bash build.sh --make_clean
    bash build.sh -j8
    DEVICE_ID=0 bash build.sh -j8 -e

Run python3 tools/cross_check.py before the CANN build. See docs/design.md and
docs/selfcheck.md for the static-shape assumption and validation status.
