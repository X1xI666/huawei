# Ascend C ConcatD

面向 CANN 9.0.0 / ascend910b 的 ConcatD 算子源码与验证工具。支持模板注册的 11 种 dtype、ND 连续输入、动态输入数量、任意合法拼接轴、负轴、空张量；纯整数视图搬运，保留输入比特。

**当前状态：已完成编码及可移植源码模型验证，尚未在 CANN 9.0.0 / 910B 上编译或验收，不能认定达到 TBE 性能的 95%。** 2026-12-03 的本机测试：1254 个用例 × 正常/错位地址，均通过 NumPy、原始 reference.impl、真实 kernel 源码的同步 DMA 模型三方比对。模型不验证 CANN API 二进制兼容、事件同步或真实设备性能。

- [设计与边界条件](docs/design.md)
- [实际自检结果、未执行项及性能表](docs/selfcheck.md)
- [正常地址完整结果](docs/validation/portable.csv)、[错位地址完整结果](docs/validation/portable_misalign.csv)

## 在 AtomGit Notebook / 910B 上运行

先进入平台的持久化工作目录，然后执行：

```bash
git clone https://github.com/X1xI666/huawei.git concatd
cd concatd
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c 'import numpy, ml_dtypes, torch; print("reference dependencies ready")'
bash tools/probe_env.sh
bash build.sh -j8
DEVICE_ID=0 bash build.sh -j8 -e
```

依赖缺失时先在当前 Python 环境补齐 NumPy、ml_dtypes，并使用平台已有的 PyTorch。CANN set_env.sh 的路径若不同，以平台实际安装目录为准。不要从本机可移植测试结果推断云端命令已经通过。

官方样例仅测一个 shape；跑通后执行完整泛化矩阵：

```bash
REQUIRE_REFERENCE=1 DEVICE_ID=0 bash tools/run_matrix.sh
```

这会编译独立的 ACLNN 测试器，生成 1254 个确定性用例，实际调用自定义算子，检查前后各 64B 哨兵、整数精确相等、浮点逻辑比较与比特一致性。结果位于 `artifacts/matrix/results_npu.csv`。`SUITE=smoke` 可先跑 330 个较小的覆盖用例；`--large` 额外生成 >2GiB 的用例，需要足够主机/设备内存，默认不开启。

CPU UT 需要 GoogleTest 1.14 源码、nlohmann/json 头文件及工具链 tikicpulib：

```bash
NLOHMANN_JSON_INCLUDE_DIR=/实际/json/include \
GTEST_SOURCE_DIR=/实际/googletest \
bash build.sh -j8 -u
```

UT 新增/更新了 6 个 tiling、8 个形状推导和 6 个 kernel 用例，动态输入实例、tiling 字段、key 和 fixture 已同步。它们仍需要在实际 CANN 工具链运行。

## 性能测量

矩阵工具编译完成后：

```bash
export ASCEND_CUSTOM_OPP_PATH="$PWD/build/packages/vendors/concat_d_custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$PWD/build/packages/vendors/concat_d_custom/op_api/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
python3 tools/bench.py --device 0
msprof --application="python3 tools/bench.py --device 0" --output=artifacts/profile
```

设备事件筛查：同 device、同 stream，每个 API 预热 20 次、取 50 次均值，比较自定义 ConcatD 与内置 aclnnCat。`builtin_us/custom_us >= 0.95` 才满足相应吞吐比。需要进一步从 msprof 确认内置 Cat 的实际后端是 TBE，并用 kernel Task Duration 核对；事件均值本身不足以认定赛题性能通过。小 shape 若适用题目例外，还需提交真实仿真图与分析。

## 无 NPU 的本机检查

准备 C++17 编译器及 NumPy、ml_dtypes、CPU PyTorch 后：

```bash
python3 tools/static_check.py
REQUIRE_REFERENCE=1 bash tools/run_portable.sh
```

可移植 runner 编译真实 kernel 类，替换 SDK 为带 GM/UB 边界检查的同步 DMA 模型。额外检查整数溢出、空输出与 >4GiB 分块，**不实际分配 >4GiB 内存**。错位测试将 GM 基地址偏移一个完整元素，验证非 32B 起点处理。

## 工程约束

原始 `build.sh`、顶层及 host/kernel CMake、算子定义、examples、samples/reference.py、sample.py、case.json 均保持不变。新工具使用独立的 tools/CMakeLists.txt。只提交源码、脚本和文档，不提交 RUN、对象文件、模型测试程序或生成的 bin。

N>128 的非等长输入需要动态输入描述符含 shape 区，详见设计文档。标量扩展、未知 shape 及真实硬件同步仍需 CANN 验证。性能优化基于当前通用策略，不包含未经实测的达标承诺。
