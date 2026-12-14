# 这次 RHT 是怎么改进去的

适用版本：个人仓库 `iceyzhao1/verl-ascend-recipe`，分支 `feat/fsdp-turbo-rht-unfused`；以下实现依据代码提交 `3892594`。记录日期：2026-12-14。

## 1. 先看改完后的样子

**这次把“量化前旋转”接进了真实 MXFP8 计算，并把训练、权重导出和生成三处接通。优化器仍然更新原来的高精参数。**

单次矩阵乘法的变化是：

```text
改前：高精操作数 ─────────→ MXFP8 量化 → 真实低精矩阵乘法 → 高精输出
改后：高精操作数 → 配对 RHT → MXFP8 量化 → 真实低精矩阵乘法 → 高精输出
```

这里“配对”很关键：一次乘法的两个输入，要沿同一个求和维度使用同一个正交旋转。忽略量化和浮点舍入时，乘积保持不变；引入量化后，改变的是量化误差。

这次沿用了之前 RHT 的分块 Hadamard 与随机符号构造思路，但乘法使用 NPU 的真实 FP8 GEMM/GMM，不是在反量化后的高精张量上模拟乘法。当前实现没有新增融合算子。

## 2. 代码具体放在哪里

**fork 中交付的是运行模块、安装器和依赖补丁。实际训练代码分布在三个依赖仓，安装器负责把接入口加进去。**

| fork 内的文件（均在 `low_precision/fsdp_turbo/rht/`） | 负责什么 |
|---|---|
| [a5_rht.py](a5_rht.py) | 旋转、Dense/MoE 前反向、导出与生成的公共实现 |
| [install.py](install.py) | 检查依赖版本、备份并安装四处接入口，也支持恢复 |
| [dependency-hooks.patch](dependency-hooks.patch) | 四处依赖源码改动的可审查差异 |
| [run.sh](run.sh) | 在原启动器外增加 RHT 开关、Ray 环境变量和 eager 配置 |
| [test_reference.py](test_reference.py) | 单层数学、NPU 数值、空专家和接入口测试 |
| [supervise.sh](supervise.sh) / [collect.py](collect.py) | 限时运行、保存退出码、汇总验收证据 |

安装器实际修改的四个文件如下。路径相对于远端个人 `fsdp-workspace/`：

| 依赖文件 | 插入位置与行为 |
|---|---|
| `torchao-ascend/torchao_npu/features/training/mxfp8/config.py` | 转换后 Linear 的 forward：开启 RHT 时调用 `dense(x, w)`；bias 仍在乘法后相加 |
| `torchao-ascend/torchao_npu/features/training/mxfp8/mx_gmm.py` | `mx_quant_group_gemm`：开启时转入 `grouped(...)`，保留外层路由与专家分发结构 |
| `verl/verl/utils/qat/ascend_modelslim.py` | `_export_weight`：在原权重量化前，生成临时旋转权重 |
| `vllm-ascend/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py` | Dense/MoE 的激活量化前旋转，并拆开需要插入 RHT 的 SwiGLU 量化路径 |

本地正式工作副本是当前项目下的 `rht/repo/`，没有在旧的 `D:/MyProjects/verl-ascend-recipe` 工作副本里修改实现。远端运行模块位于个人 `fsdp-workspace/rht-runtime/a5_rht.py`。

## 3. 训练端：三次乘法，各自准备旋转输入

一个 Linear 的训练涉及三次不同的矩阵乘法。不能只把前向的旋转结果保存下来，直接拿去做全部反向。

用 `X[T,K]` 表示输入，`W[N,K]` 表示权重，`G[T,N]` 表示上游梯度：T 是展平后的 token 数，K 是输入通道，N 是输出通道。

| 路径 | 原计算 | 这次沿哪里旋转 | 两个配对操作数 |
|---|---|---|---|
| 前向 Fprop | `Y = X Wᵀ` | 输入通道 K | X、W |
| 激活梯度 Dgrad | `dX = G W` | 输出通道 N | G、Wᵀ |
| 权重梯度 Wgrad | `dW = Gᵀ X` | token 数 T | Gᵀ、Xᵀ |

**每一行都先旋转，再单独量化对应的两个操作数，最后调用真实低精乘法。** 所以，“加前反向旋转”还包括反向的 G；并非只处理前向 X 和 W。

### Dense：为什么自定义 backward

`_Dense.forward` 在计算前向之外，还预先准备并保存两组反向操作数：沿 N 旋转量化后的 `Wᵀ`，以及沿 T 旋转量化后的 `Xᵀ`。反向拿到 G 后，再为 Dgrad/Wgrad 分别旋转、量化 G。

这样做有两个原因：一是每次乘法的归约轴不同；二是避免把 FSDP 前向临时聚合的完整高精权重长期保存在反向上下文中。返回的 `dX/dW` 仍对应原始坐标，优化器继续更新原 W。

这里自定义的是低精梯度近似：没有对离散量化器求精确导数，也没有把整个过程直接交给普通自动微分。

### MoE：为什么必须按专家分别处理 token

MoE 的权重内部采用 `[专家数,K,N]` 布局，因此前向需要先调整视图，再沿 K 旋转权重。激活梯度沿 N 处理；权重梯度的特殊之处在于，每个专家收到的 token 数不同。

例如三个专家分别收到 `[3,0,5]` 个 token：

```text
原分段：专家0的3行 | 专家1的0行 | 专家2的5行
补齐后：专家0的32行| 专家1的0行 | 专家2的32行
新累计边界：32, 32, 64
```

Wgrad 对每个专家的 X/G 配对补零、沿 token 维旋转，再重建累计边界，调用分组量化和分组乘法。不能跨专家混合 token，否则会把属于不同权重的梯度混在一起。

**旋转后补齐的行不能马上裁掉。** 零值经旋转会分散到整个块，需要保留完整块参与求和，才能维持配对乘积关系。空专家不增加 token，其权重梯度应为零。

当前逐专家处理包含 `groups.cpu().tolist()` 和 Python 循环，会引入主机同步与调度开销；这是参考实现的一项性能限制。

## 4. 权重同步和生成：为什么也要一起改

如果训练端使用旋转后的乘法，但生成端只收到普通量化权重，生成和训练就没有接通。

```mermaid
flowchart LR
  W["原参数 W"] --> T["训练：临时配对旋转、量化、低精乘法"]
  T --> U["原坐标梯度 → 优化器更新 W"]
  U --> E["导出：临时旋转 W，再量化"]
  E --> V["同步 FP8 权重与 scale 给 vLLM"]
  X["生成时的高精激活 X"] --> R["配对旋转 X，再量化"]
  R --> M["生成侧低精乘法"]
  V --> M
```

导出端调用 `export_weight` 产生临时旋转权重，再交给原有 MXFP8 导出流程。生成端在激活量化前使用相同的前向旋转。原参数和优化器状态不永久旋转，scale 则必须根据旋转后的数值重新计算。

MoE 生成有两个插入点：

```text
输入 → RHT → 量化 → gate/up 乘法 → SwiGLU → RHT → 量化 → down 乘法
```

原路径把部分 GMM、SwiGLU 和量化融合起来，中间不能直接插入第二次 RHT。因此开启 RHT 时，`apply_gmm1_act_quant` 改为依次执行：

1. `apply_gmm1` 得到中间高精结果。
2. `npu_swiglu` 计算激活。
3. `apply_act_quant` 内先旋转，再量化，供 down 投影使用。

这就是本次“先不做融合”的实际落点。当前也没有新增 RHT 与量化融合内核。

## 5. 算子和启动行为有什么变化

| 功能 | 当前实现 |
|---|---|
| RHT | FP32 的 32 元素分块矩阵乘法，随后转回输入 dtype |
| 普通 MXFP8 量化 | `npu_dynamic_mx_quant` |
| Dense 低精乘法 | `npu_quant_matmul` |
| MoE 分组量化 | `npu_grouped_dynamic_mx_quant` |
| MoE 低精乘法 | `npu_grouped_matmul`，前向/Dgrad 与 Wgrad 使用对应分组模式 |

旋转矩阵由归一化 Hadamard 矩阵和随机符号构造，按设备及 seed 缓存；默认 seed=0，同一 32×32 矩阵重复作用于各块。特征维不满足 32 对齐会报错，token 归约维则使用显式补齐。

原代码的双轴量化优化不能直接代替上述处理，因为两个归约方向需要不同的旋转输入。参考实现为相应乘法分别准备量化数据和 scale，代价是额外旋转、量化与访存。

开关与范围需要注意：

- `A5_RHT_ENABLE=1` 才进入新路径；未开启时，已安装的接入口仍走原实现。
- `A5_RHT_TARGETS=fprop,dgrad,wgrad` 控制哪些方向旋转。仅选 F 不会把反向切成高精，反向仍是新后端的低精计算。
- 开关会作用于当前被转换的 Actor 和 Reference 模块；Reference 也使用前向 RHT，暂时没有按角色独立关闭的接口。
- 模块筛选沿用已有流程，并未把整个模型的所有操作都改成 RHT；训练和生成侧的层筛选是否完全一致仍需专门核对。
- 包装启动器向 Ray worker 显式传递开关和 seed，并开启 `enforce_eager=True`。原个人启动器本身保留。
- 当前支持 E4M3、block 32、JIT 量化；MoE 要求关闭低精 AllGather，并使用累计专家边界。安装器会拒绝不匹配的依赖源码哈希。

安装记录、原文件备份和哈希在个人 `artifacts/rht-install.json`。恢复时也先核对哈希，避免覆盖安装后的其他改动；具体安装/恢复命令见 [README](README.md)。

## 6. 到底验证到了哪一步

| 已验证 | 结论边界 |
|---|---|
| CPU 无量化的 F/D/W 坐标关系 | 配对旋转的输出和原坐标梯度检查通过 |
| NPU Dense 与独立 FP32 反量化乘积参考 | F/D/W 相对 L2 误差约为 0.00163 / 0.00163 / 0.00165；这是乘法实现对照误差，不是模型精度下降比例 |
| MoE 逐专家对照、空专家、token 尾块 | 三条路径与独立逐专家 Dense 计算匹配 |
| 转换、导出、生成接入口 | 检查通过，原权重不被原地改写 |
| Qwen3-30B-A3B + GSM8K 八卡真实单步 | exit=0、step=1、loss=0.05304、grad_norm=0.37256；80 条回答，7 个题组有组内奖励差异 |

真实单步中的生成约 872 秒、Actor 更新约 161 秒、训练步总计约 1079 秒；加初始化整轮约 27 分钟。RHT 和 eager 设置都改变了，不能据历史运行时间单独推算 RHT 开销。

随后启动的连续两步验证已按用户“别用了”的要求停止，**没有两步通过结论**；停止后确认八卡无计算进程。此文编写期间没有启动新测试。

还没验证：更新后下一批生成的完整连续流程、多步稳定性、checkpoint 恢复、与无 RHT/BF16/旧 QAT 的精度对照，以及 RHT 的独立性能代价。历史间歇 Cumsum/HCCL 问题也没有因此被认定修复。

## 7. 想看源码，按这个顺序

以下链接固定到所分析的提交，避免后续分支变动导致位置漂移：

1. [四处依赖接入口](https://github.com/iceyzhao1/verl-ascend-recipe/blob/389259403e1132182c373972a126d31cbb044389/low_precision/fsdp_turbo/rht/dependency-hooks.patch)：先看系统在哪里转入新实现。
2. [矩阵构造与旋转，a5_rht.py 第 46 行](https://github.com/iceyzhao1/verl-ascend-recipe/blob/389259403e1132182c373972a126d31cbb044389/low_precision/fsdp_turbo/rht/a5_rht.py#L46)：确认旋转发生在高精数据上。
3. [Dense 前反向，第 82 行](https://github.com/iceyzhao1/verl-ascend-recipe/blob/389259403e1132182c373972a126d31cbb044389/low_precision/fsdp_turbo/rht/a5_rht.py#L82)：对应上面的三条乘法路径。
4. [MoE 前反向，第 132 行](https://github.com/iceyzhao1/verl-ascend-recipe/blob/389259403e1132182c373972a126d31cbb044389/low_precision/fsdp_turbo/rht/a5_rht.py#L132)：重点看第 160 行起的专家内 token 补齐。
5. [运行结果与限制](VALIDATION.md)：区分功能通过和精度、性能尚待验证。

### 附：配对旋转为什么不需要再把输出旋转回来

设 R 是相应归约维上的分块正交矩阵，满足 `R Rᵀ = I`。忽略量化和浮点舍入时：

```text
前向： (X Rk) (W Rk)ᵀ       = X Wᵀ
Dgrad：(G Rn) (Wᵀ Rn)ᵀ     = G W
Wgrad：(Gᵀ Rt) (Xᵀ Rt)ᵀ    = Gᵀ X
```

Rk、Rn、Rt 分别作用于 K、N、T。旋转在两侧求和过程中抵消，输出本来就在原坐标中；这与把整个网络参数永久变换到另一套坐标的方案不同。真实 MXFP8 量化加入后，上述等式成为近似关系，需要通过数值与模型对照衡量误差。
