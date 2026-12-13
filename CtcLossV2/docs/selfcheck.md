# Self-check

- Target: CANN 9.0.0, Ascend910B/Ascend910B4.
- Semantics source: supplied samples/reference.py.
- Independent Python cross-check: run python3 tools/cross_check.py.
- Static source check: run python3 tools/static_check.py.
- Build: bash build.sh --make_clean && bash build.sh -j8.
- NPU example: DEVICE_ID=0 bash build.sh -j8 -e.

Local Windows does not contain CANN, so a successful CANN compile and NPU result
must be recorded only after running the commands in AtomGit Notebook. Until that
happens, build/NPU validation is pending, not claimed as passed.

Known contract: static output width uses targets width; test cases must set every
target length to that width. Performance has not been measured and is not claimed.
