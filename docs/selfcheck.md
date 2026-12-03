# ConcatD 自检报告

## 当前云端上机状态（用户日志）

后续 32B 设备诊断实际输出 `[1128354884,0,2,32,32,4,1,40]`：magic 正确，
key=0，设备端 inputNum=2/totalBytes=32/coreBytes=32/elemSize=4 正确，但原生 ListTensorDesc.GetSize=1，
指针表偏移为40。这定位到原始 Init 中的数量不一致提前退出，排除了“kernel 完全没有执行”的猜测。
已实现带布局/轴长/前缀校验的指针表回退路径，并在本机重测原生和强制 count=1 的同步模型。
设备诊断会有意覆盖样例输出，因此诊断版本的 FAILED 不是修复后准确率结果；
必须恢复正常 concat_d.cpp、重新编译运行，才可判断 NPU 正确性是否恢复。

描述符修复后的同步模型回归：正常接口计数 1254/1254、强制接口计数为 1 时 1254/1254、
强制计数为 1 且 GM 地址错位时 1254/1254；三轮 NumPy、reference.impl、实际 kernel 类均一致，
所有哨兵保持完整。新增证据为 `validation/portable_legacy_list.csv` 和
`validation/portable_misalign_legacy_list.csv`；`validation/portable.csv` 已更新为当前修订的正常计数结果。
这共 3762 次为本机同步模型测试，不是 3762 次 NPU 上机验证。

在云端修复 `std::gcd` 后，用户日志已显示 CANN 9.0.0 构建成功并生成 aarch64 RUN 包。
运行时发现一个设备，编号 0；安装 ml_dtypes 0.5.3 后，样例数据生成及 ACLNN 样例调用完成，
数值校验失败 `mismatched=8/8`。输入及 golden 正常，实际输出为 32 个零字节。
生成的 kernel JSON 显示 AIV / VectorCore / RT_DEV_BINARY_MAGIC_ELF_AIVEC。

这尚不能证明 kernel 实际执行或数据映射正确，当前正检查真实 host tiling、描述符和提前退出条件。
`tools/debug_tiling.py` 提供可移除的 host 诊断输出，不在 kernel 打日志。
报告后文的最初本机测试记录不代表云端 NPU 通过；当前 NPU 正确性状态明确为失败待修复。

## CANN 9.0.0 首次云端编译反馈与修复

用户提供的云端日志显示：CANN 9.0.0 在 `npu_op_code_gen` 阶段报
`'gcd' is not a member of 'std'`，位于公共调度头的小行分核计算。
顶层 CMake 虽设置 C++17，代码生成器内部的独立编译并未提供该标准库接口。
已将 `std::gcd` 替换为非负整数的欧几里得算法，移除不必要的 `<numeric>` 依赖；不改构建脚本。

本机修复验证：`tests/portable/schedule_compat.cpp` 用 `-std=c++11 -Wall -Wextra -Werror`
编译并通过，穷举 1–4096 的行宽与 32 的最大公约数，并检查小行 UB、整行/32B 核间对齐。
真实 kernel 的可移植 runner 重新编译并通过溢出、空输出、>4GiB 规划检查。
该修复尚需用户在云端重新编译确认，不能将第一次编译失败或本机兼容检查记为 CANN 编译成功。

日期：2026-12-03（Asia/Shanghai）。目标 CANN 9.0.0、ascend910b 为用户指定环境；以下明确区分实际执行结果与待执行项目。

## 实际环境指纹

```
Python 3.12.8 [MSC v.1942 64 bit (AMD64)]
platform=win32
ASCEND_HOME_PATH=None
NumPy 2.5.5
ml_dtypes 0.7.0
PyTorch 2.15.0+cpu
portable compiler: Zig 0.13.0 (Clang), x86_64-windows-gnu
bash / cmake / npu-smi / CANN SDK: 当前执行环境不可用
```

Python 包与临时编译器只用于隔离的工作目录，没有提交到仓库。首次构建临时编译器的 libunwind 出现 Windows dllexport 警告；最终源码编译使用缓存后的工具链，`-Wall -Wextra -Werror` 编译返回 0，stdout/stderr 均为空。

## 实际执行命令与结果

可移植模型等效编译命令（Windows 本次通过 Zig c++ 指定 GNU Windows target 执行）：

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Itests/portable \
    tools/portable_runner.cpp -o portable_runner
portable_runner --self-test
python3 tools/gen_cases.py --suite full --out <case-dir>
python3 tools/verify_matrix.py --cases <case-dir> --runner <portable_runner> \
    --backend portable --require-reference
python3 tools/verify_matrix.py --cases <case-dir> --runner <portable_runner> \
    --backend portable --require-reference --misalign
python3 tools/static_check.py --template <original-code-dir>
```

实际输出摘要：

```
PASS: portable overflow/empty/>4GiB scheduling checks
GENERATED 1254 cases, 14140826 output bytes
PORTABLE 1254/1254 PASS; reference={'PASS': 1254, 'FAIL': 0, 'SKIP': 0, 'UNSUPPORTED': 0}
Portable synchronous DMA model only; this is NOT CANN/NPU validation.
PORTABLE 1254/1254 PASS; reference={'PASS': 1254, 'FAIL': 0, 'SKIP': 0, 'UNSUPPORTED': 0}
Portable synchronous DMA model only; this is NOT CANN/NPU validation.
Protected-file SHA256 comparisons: 12
PASS: static source checks
```

初轮未安装 torch 时 reference 为 SKIP；安装隔离 CPU 参考依赖后，使用 `--require-reference` 重跑，表中报告的是三方全部 PASS 的结果，没有将 SKIP 计作三方通过。参考输入额外复制为可写 NumPy 数组，未改动 reference.py。浮点比较忽略 sNaN 转浮点的运行时警告，但仍做 equal_nan 逻辑比较及原始比特保真检查。

完整逐用例证据：[portable.csv](validation/portable.csv)、[portable_misalign.csv](validation/portable_misalign.csv)。每条包含 shape、轴、N、字节数、后端、逻辑比较、比特比较、reference 状态及误差。错误用例数为 0。

## 泛化矩阵结果

| dtype | 正常地址 | 错位地址 | reference.impl 比对 | 最大有限值绝对误差 |
|---|---:|---:|---:|---:|
| float16 | 114/114 | 114/114 | 228/228 | 0 |
| float32 | 114/114 | 114/114 | 228/228 | 0 |
| bfloat16 | 114/114 | 114/114 | 228/228 | 0 |
| int8 | 114/114 | 114/114 | 228/228 | 0 |
| int16 | 114/114 | 114/114 | 228/228 | 0 |
| int32 | 114/114 | 114/114 | 228/228 | 0 |
| int64 | 114/114 | 114/114 | 228/228 | 0 |
| uint8 | 114/114 | 114/114 | 228/228 | 0 |
| uint16 | 114/114 | 114/114 | 228/228 | 0 |
| uint32 | 114/114 | 114/114 | 228/228 | 0 |
| uint64 | 114/114 | 114/114 | 228/228 | 0 |

覆盖 rank 1–5、轴 0/最后维/中间维/-1/-rank、N=1/2/3/8/129、轴长度 1/7/13/33/1024/100003、空轴/空 outer/空 inner、1 元素、<512B、小行拼接、跨 UB、多核以及 uint64 高位、NaN/Inf/正负零/随机浮点位型。该矩阵采用有界组合覆盖，不是全部维度的笛卡尔积。两个地址变体均检查前后哨兵及每次 GM/UB 访问边界。

> 上表后端是同步模型，不是 NPU。它不模拟硬件流水线和核间竞争。

## 要求的 CANN 四条命令

| 命令 | 当前实际状态 | 需要的环境 |
|---|---|---|
| `bash build.sh --make_clean` | 未运行 CANN；本机无 Bash | Linux Notebook |
| `bash build.sh -j8` | 未运行；没有 CANN SDK | CANN 9.0.0 |
| `DEVICE_ID=0 bash build.sh -j8 -e` | 未运行；没有 NPU | 910B 与生成的 RUN 包 |
| `NLOHMANN_JSON_INCLUDE_DIR=... GTEST_SOURCE_DIR=... bash build.sh -j8 -u` | 未运行；没有 CANN/tikicpulib/GTest | 对应开发依赖 |

未产生 CANN 编译成功行、NPU PASSED 行或 CANN UT PASS 计数，不能提供不存在的四份日志尾部。已准备 14 个 host UT 和 6 个 kernel UT；这里只报告已编写，不声称运行通过。`tools/validate_cloud.sh` 会在实际平台保存 environment/build/example/ut/matrix/bench 日志，且 pipefail 保证失败不会被 tee 隐藏。

## 性能对比表

| 输入 shape / 轴 | TBE μs | Ascend C μs | TBE/Ascend C | ≥95% |
|---|---:|---:|---:|---|
| [100003]+[13], 0 | 未测 | 未测 | — | 未判定 |
| 2×[1024,1024], 0 | 未测 | 未测 | — | 未判定 |
| [32,127,1024]+[32,65,1024], 1 | 未测 | 未测 | — | 未判定 |
| [100003,1]+[100003,7]+[100003,13], -1 | 未测 | 未测 | — | 未判定 |
| [3]+[5], 0 | 未测 | 未测 | — | 未判定 |

结论：**没有设备性能证据，不能认定达到原 TBE 的 95%。** bench 工具先提供内置 aclnnCat 设备事件筛查；内置 Cat 后端必须用 msprof 核实是否为 TBE，验收以实际 kernel Task Duration 为准。小 shape 的性能仿真图未生成，不能用主机图或模型时间替代。

## 静态检查与风险

- 12 个受保护文件的 SHA256 与原始模板一致；op_host/op_kernel 无未完成标记、kernel 无日志打印。
- 原始模板中的尾部空格/空白行保留；首次空仓导入的全仓 `git diff --check` 会报告这些既有格式问题，新增/修改的实现与工具另行检查。
- tiling、kernel、CPU fixtures 共用结构体；动态输入 UT 使用一个 IR 输入的多个实例。
- 所有输出大小乘法、拼接长度和、分核对齐有 int64 溢出保护；>4GiB 只测试规划，不代表设备大内存用例已执行。
- 连续路径及小行路径分配与释放成对；空输出在 UB/GM 初始化前返回。
- 不能由 C++ 同步模型证明真实 CANN API 编译兼容、S/MTE 事件正确性或并发内存安全；必须执行上面的 CANN 命令。
- N>128 的非等长输入回退依赖包含 shape 的动态描述符。pointer-only 变体仅支持等长轴尺寸；真实平台的描述符生成方式仍需核实。
- 标量扩展、未知 rank/未知维由 host 实现及待运行 UT 覆盖，未作为 NumPy/torch 三方矩阵中的合法标量输入。
- 泛化范围限于模板注册的 ND 与 11 种 dtype。题目最终若额外要求其他物理格式，需要另行实现/验收。
- 小行路径有 UB 标量拼接开销；超过 128 个输入使用顺序扫描，尚未证明这些场景的性能满足评分线。

## GitHub 交付状态

已创建本地 Git 仓库与实现提交 `caaaa09`，原桌面模板未被修改。目标远端为 `https://github.com/X1xI666/huawei.git`。

本次推送未完成：GitHub API 可以读取仓库信息，但 github.com 的 Git 服务连接连续超时；GitHub CLI 未登录，现有 Git 凭据助手也没有返回可用写入凭据（状态 128）。查询远端 main 返回 `Git Repository is empty`，不能把本地 commit 报告成已上传。

完整源码、文档和两份逐用例 CSV 已保存在本地提交，并另行导出源码 ZIP。需在本机使用 `gh auth login --hostname github.com --git-protocol https --web` 完成登录后继续推送；无需将密码/token 发到聊天或写入仓库地址。若 github.com 的 Git 服务仍不可达，可在授权后使用可达的 GitHub API 继续上传。
