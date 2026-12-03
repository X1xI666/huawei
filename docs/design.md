# ConcatD 设计说明

## 范围与接口

目标环境为 CANN 9.0.0、ascend910b、AIV。保持模板的算子名、动态输入 `input_values`、输出 `output_data`、属性 `concat_dim`、11 种 dtype 与 ND 注册不变。

本算子只搬运数据。FP16/BF16/16 位整数使用 uint16 视图，FP32/32 位及 64 位整数使用 uint32 视图，8 位整数使用 uint8 视图；64 位数据以两个 32 位字搬运，完全不进行数值转换。数据类型本身不选择 tiling key，key 0/1 分别选择连续段路径与小行拼接路径。

标量按题目附带提示词扩展为长度 1 的一维输入。原始 `reference.py` 使用 torch.cat，直接输入标量会拒绝；这个扩展需要单独在 CANN 上验收，不能声称已经与 TBE 的标量语义核实一致。ND 之外的格式不在当前模板注册范围内。

## 形状推导与检查

通过 `GetComputeNodeInfo()->GetInputInstanceInfo(0)->GetInstanceNum()` 取得动态输入实例数，通过 `GetDynamicInputShape(0,i)`、`GetDynamicInputDesc(0,i)` 访问每个输入。没有使用未确认的 `GetDynamicInputNum`。

形状推导验证输入数量、rank、dtype、轴范围、非拼接维一致性及长度和溢出。负轴仅在范围检查后加 rank，避免极端负数溢出。已知维和未知维分别跟踪：未知维输出 -1，但仍拒绝其他已知输入之间的尺寸冲突；未知 rank `[-2]` 保留为未知 rank。静态 tiling 只接受已解析的非负维度，另外验证输入/输出 ND、dtype、输出 shape、平台核数、UB 大小及所有乘积。

## 数据映射

令归一化轴为 d，元素宽度为 e：

```
outer = product(shape[k], k<d)
inner = product(shape[k], k>d)
c[i] = shape_i[d]
C = sum(c[i]); prefix[i] = sum(c[j], j<i)
rowBytes = C*inner*e
totalBytes = outer*rowBytes
```

输入 i、外层行 o 的连续段长度为 `c[i]*inner*e`。源偏移为 `o*c[i]*inner*e`，输出偏移为 `(o*C+prefix[i])*inner*e`。这些段顺序覆盖输出，空段跳过。N=1 将整份输入视为连续字节区间直接拷贝；outer=1 不做逐行展开。

## 多核与 UB

公共 host 规划函数在 `op_kernel/concat_d_schedule.h`，由 tiling 与测试共同调用。

```
budget = floor32(min(UB/(2*BUFFER_NUM), 32768)), BUFFER_NUM=2
requestedCores = min(AIV, ceil(totalBytes/512))
coreBytes = alignUp(ceil(totalBytes/requestedCores), unit)
usedCores = ceil(totalBytes/coreBytes)
```

常规路径 unit=32。每核负责 `[core*coreBytes,min(totalBytes,(core+1)*coreBytes))`，按剩余长度计算终点以避免加法溢出。对齐后重新计算 usedCores，最后一个核始终非空。totalBytes=0 启动一个 no-op 核，初始化前直接返回，不读描述符、不分配 UB。

常规 ubBytes 为 `max(32,min(budget,floor32(maxBlockBytes)))`；大块最高 32KiB，小 shape 避免初始化无用的大 UB。纯搬运用深度 2 的 `TQueBind<VECIN,VECOUT>`，直接建立 MTE2/MTE3 同步，不额外复制一份 UB。无需 workspace。

## 连续段搬运与对齐

每核首先定位所在外层行和输入段：缓存的 prefix 数组用二分查找，超过 128 个输入时顺序扫描描述符中的轴长度。每个连续段分成不超过 ubBytes 的 tile。

只有输入绝对地址、输出绝对地址和长度均为 32B 对齐才用普通 DataCopy；其余情况用 DataCopyPad 的字节长度参数。GM→UB 的补齐内容不会写回 GM，UB→GM 只提交有效字节数。GM 起点非 32B 对齐同样使用 DataCopyPad，不向下取整源指针，也不额外读取前后 32B。

每个核的输出边界以 32B 划分；一个核内部的段即使不对齐也按顺序提交。各核没有重叠的输出字节或共享的 32B 边界块。末尾只写剩余有效字节。

## 小行路径

满足 inner=1、outer>1、2≤N≤128、rowBytes≤min(4096,budget)、最大输入段<32B 时选择 key=1。

每个输入用一次多 block DataCopyPad 读入多行，输入行在 UB 中按 32B 补齐。以整数视图在 UB 内将有效字段拼入输出行缓冲，然后一次 DMA 写出整个行批次。uint32/uint16/uint8 的 UB 访问保持比特不变。标量只访问 UB，不逐字节读取 GM。

rowsPerTile 同时受输出 UB 容量、最大补齐输入段 UB 容量、outer、DMA blockCount 上限限制。核间 unit 改为 `lcm(rowBytes,32)`，使分核边界既是整行又是 32B 边界。MTE2→S、S→MTE2、S→MTE3、MTE3→S 使用显式事件保护 UB 标量读写和缓冲复用；队列各自仍为双缓冲。总分配不超过 `4*ubBytes`。

这是减少碎片 DMA 的实现方案，尚无设备实测；UB 标量拼接、128 个 GlobalTensor 对象的初始化和非对齐搬运都可能成为性能瓶颈。不能由可移植模型的正确性结果推断此路径优于 TBE；应根据 msprof 决定是否换为向量重排/更多专用路径。

## 动态输入数量与描述符

N≤128 缓存所有指针、轴长度与前缀，循环内不重新绑定 GlobalTensor。N>128 不访问固定数组，指针通过 ListTensorDesc 按需取得，轴长度从真实描述符的 shape 区按需读取；每段绑定一次，分 tile 时不重新绑定。

核对过的形状描述符布局为：首个 uint64 是指针表字节偏移；每个输入有一个 `rank | index<<32` 与 rank 个维度；最后为 N 个指针。这与原始 CPU fixture 的 `{40,1,3,4294967297,5,ptr0,ptr1}` 一致。

原生 ListTensorDesc 负责指针与数量解析；N>128 的 shape 回退路径验证 rank 和指针表偏移。另有 24 字节头的 pointer-only 描述符变体：仅当 host 确认所有 c[i] 一致时使用 tiling.uniformSize。**N>128 且 c[i] 不同需要含 shape 的描述符**；若目标 CANN 实际提供 pointer-only 变体，必须先修正元数据传递方案再验收，该条件不能通过泛化输入数量的模型测试排除。

云端 CANN 9.0.0 的设备诊断实际得到 `schMode=0,inputNum=2,totalBytes=32,coreBytes=32,elemSize=4`，
但原生 `ListTensorDesc::GetSize()` 返回 1，描述符指针表偏移为 40。旧的数量交叉检查使 kernel 提前退出。
现保留原生数量一致时的指针访问；数量不一致时，先验证指针表偏移的 8B 对齐、shape 区所能容纳的
输入数量、每个输入的 rank、各轴长、前缀和及总拼接长度，再按 host 输入数访问描述符指针表。
不把不可靠的原生 count 用作指针索引上界，也不删除所有边界检查。
pointer-only 描述符检查 24B 头与哨兵；N>128 仍要求 host uniformSize 可用。

可移植模型增加 `--legacy-list-size`，使 SDK 模型强制返回 1 且原生指针访问拒绝第二个输入，
从而验证回退路径确实解决该兼容问题。此模型回归仍需随后在云端跑正常输出样例确认。

公开接口核对来源（用于确认方法签名，不等同于已安装 CANN 9.0.0 的二进制兼容证明）：

- [ListTensorDesc 接口](https://github.com/hicann/asc-devkit/blob/master/include/basic_api/kernel_operator_list_tensor_intf.h)
- [910B 描述符实现](https://github.com/hicann/asc-devkit/blob/master/impl/basic_api/dav_c220/kernel_operator_list_tensor_impl.h)
- [动态输入官方示例的镜像](https://github.com/hicann/asc-devkit/blob/master/examples/01_simd_cpp_api/03_basic_api/04_memory_management/list_tensor_desc_input/list_tensor_desc_input.asc)
- [ComputeNodeInfo 接口镜像](https://github.com/Atlas-Ascend-Fork/metadef/blob/8.5.0-beta.1/inc/external/exe_graph/runtime/compute_node_info.h)

## 验证与性能口径

可移植程序使用同一个 kernel 类和 host 调度函数，但替换了 SDK 的同步 DMA/队列模型，只能验证地址算法、容量和比特保真，无法验证真实 SDK 编译、事件同步、硬件越界、竞争或速度。CPU tikicpulib UT 与 NPU 集成测试另行保留。

NPU 测试器实际调用自定义 aclnnConcatD，输出和输入分别保留前后 64B 的 0xAB 哨兵。Python 分别比较 NumPy、未修改的 reference.impl 与算子输出；浮点逻辑比较 equal_nan，整数不经浮点转换，再加比特一致性检查。

bench 使用同一 device/stream/input/output，分别执行自定义 ConcatD 与从内置 libopapi.so 解析的 aclnnCat，每个 API 预热 20 次、测量 50 次设备事件均值。该值属于 API/设备事件筛查结果，仍可能含主机提交空隙，不等同于 kernel Task Duration。内置 Cat 的实际后端可能不是 TBE，因此必须结合 msprof 确认后端与纯 kernel 耗时后，才能得出相对 TBE ≥95% 的验收结论。小 shape 的仿真图也必须取自真实设备/仿真工具。
