# Megatron-LM 精度对齐基础设施分析

> 分析目标：梳理 Megatron-LM 中可用于"采集关键运行数据，供其他自研框架以 Megatron 为基准对齐精度"的脚本与模块。

## 结论

Megatron-LM **具备完整的精度基准数据采集能力**，覆盖逐层激活、梯度、参数、优化器状态、loss 曲线、推理输出等维度。但该系统主要为 Megatron 自身 CI 回归测试设计，缺少面向外部框架的"一键导出基准数据包"封装。

---

## 一、Golden Values 系统（Loss 曲线级对齐）

Golden Values 是 Megatron 精度回归测试的核心机制：从训练运行中提取逐 step 的标量指标，存为 JSON，后续运行与之对比。

### 1.1 Golden Value JSON 文件

- **路径模式**: `tests/functional_tests/test_cases/<model>/<test_case>/golden_values_<env>_<platform>.json`
- **规模**: 约 900 个文件，覆盖 338 个测试用例
- **平台变体**: `dev_dgx_a100`, `dev_dgx_h100`, `dev_dgx_gb200`, `lts_dgx_a100`
- **模型覆盖**: bert, gpt, gpt-nemo, hybrid, mimo, mixtral, moe, multimodal-llava, nemotron, t5
- **数据格式**:
  ```json
  {
    "lm loss": {
      "start_step": 1,
      "end_step": 100,
      "step_interval": 1,
      "values": {"1": 10.12345, "2": 9.98765, ...}
    }
  }
  ```
- **跟踪指标**: `lm loss`, `num-zeros`, `iteration-time`, `mem-allocated-bytes`, `mem-max-allocated-bytes`, `mtp_1 loss`, `generated_tokens`, `logprobs`

### 1.2 Golden Value 生成

| 文件 | 用途 |
|------|------|
| `tests/functional_tests/python_test_utils/get_test_results_from_tensorboard_logs.py` | 从 TensorBoard event 文件提取标量指标，按 step 采样，输出 golden JSON |
| `tests/functional_tests/python_test_utils/common.py` | 核心工具：`read_tb_logs_as_list()` 读取 TensorBoard、`read_golden_values_from_json()` 加载 golden、`pipeline()` 执行对比 |

### 1.3 Golden Value 对比

| 对比类型 | 文件 | 规则 |
|----------|------|------|
| 常规训练 | `test_pretraining_regular_pipeline.py` | `DeterministicTest`（bit-exact, rtol=0, atol=0）+ `ApproximateTest`（rtol=0.05） |
| Checkpoint 恢复 | `test_pretraining_resume_checkpoint_pipeline.py` | 首次运行后半段 vs 恢复运行后半段 |
| 推理 | `test_inference_regular_pipeline.py` | generated_tokens 精确匹配、logprobs abs_tol=0.001 |
| GRPO 训练 | `test_grpo_training_loop.py` | loss 1% rtol、iteration-time 15% rtol、memory 10% rtol |

### 1.4 Golden Value 管理工具

| 文件 | 用途 |
|------|------|
| `tests/test_utils/python_scripts/download_golden_values.py` | 从 GitLab/GitHub CI 下载 golden value artifacts |
| `tests/test_utils/python_scripts/compare_golden_values_kl.py` | 计算新旧 golden 值的归一化相对差异 `mean((old-new)/old)` |
| `tests/functional_tests/python_test_utils/compute_golden_statistics.py` | 多次运行后统计 min/max/mean/std，推荐容差阈值 |

---

## 二、逐层激活 / 梯度 / 参数 Dump（张量级对齐）

这是对跨框架精度对齐**最有价值**的部分：可以逐层 dump 前向激活、反向梯度、权重梯度和模型参数。

### 2.1 五种采集模式

| 采集类型 | 实现文件 | 命令行参数 | 保存内容 |
|----------|----------|------------|----------|
| 前向激活 | `megatron/training/activation_logging.py` | `--save-activations-interval N` | 所有 LINEAR_TYPES 模块的 inputs/outputs/kwargs |
| 反向梯度 (dgrad) | `megatron/training/dgrad_logging.py` | `--save-dgrads-interval N` | 所有 LINEAR_TYPES 模块的 grad_input/grad_output |
| 权重梯度 (wgrad) | `megatron/training/training.py:2162` | `--save-wgrads-interval N` | 所有参数的 `param.main_grad` |
| 模型参数 | `megatron/training/training.py:2162` | `--save-params-interval N` | 所有参数的 `param.data` |
| MoE 路由 token 分配 | `megatron/training/activation_logging.py` (TPE) | `--save-tokens-per-expert-interval N` | 每层 MoE 路由的 tokens-per-expert JSONL |

### 2.2 配置定义

配置字段位于 `megatron/training/config/training_config.py:381-394`：

```python
save_params_interval: int | None = None
save_activations_interval: int | None = None
save_tokens_per_expert_interval: int | None = None
save_wgrads_interval: int | None = None
save_dgrads_interval: int | None = None
```

### 2.3 持久化机制

统一由 `megatron/training/checkpointing.py:461` 的 `save_grads()` 函数完成：

- 输出格式: `.pth`（PyTorch state_dict）
- 目录结构: `{save_dir}/{label}/iter_{N:07d}/mp_rank_{tp:02d}[_{pp:03d}][_{ep:03d}].pth`
- 按 tensor/model-parallel rank 组织

### 2.4 Hook 机制

- **前向**: `ActivationLogger` 使用 `module.register_forward_hook(..., with_kwargs=True)` 捕获所有 `LINEAR_TYPES` 模块
- **反向**: `DataGradLogger` 使用 `module.register_full_backward_hook()` 捕获 grad_input / grad_output
- 支持的模块类型: `nn.Linear`, `nn.Embedding`, `ColumnParallelLinear`, `RowParallelLinear`, `Router`, 所有 TE 变体

---

## 三、优化器状态 / 梯度跨配置对比

### 3.1 梯度匹配测试

- **文件**: `tests/functional_tests/python_test_utils/test_optimizer_grads_match.py`
- **方法**: 加载两个或多个分布式 checkpoint，比较 optimizer `exp_avg` 张量
- **容差**: 基于浮点理论（arxiv 2506.09280 Theorem 5.3）的 Frobenius 范数相对上界
- **关键功能**:
  - `load_dist_checkpoint_pt()` — 仅提取 optimizer 张量，不加载完整 state
  - `unshard_row_parallel_state()` — 处理 TP 分片重组
  - `expected_rel_bound(l, L, C, dtype, k)` — 根据层深度和 dtype 计算理论容差

### 3.2 Checkpoint 一致性测试模式

`run_ci_test.sh` 的 `checkpoint-consistency` 模式：

1. 对多种并行配置（不同 `MODEL_ARGS_N`）各训练 1 step 并保存 checkpoint
2. 调用 `test_optimizer_grads_match.py` 跨配置对比所有 checkpoint
3. 验证不同并行策略下梯度数值等价

### 3.3 Adam beta=0 Trick

在 `tests/functional_tests/test_cases/gpt/gpt3_mcore_reruns_resume_check_grads/README.md` 中记录：

- 设置 Adam `beta1=0, beta2=0`，使 optimizer 的 `exp_avg` 直接暴露原始梯度
- 从而可以通过 optimizer state 精确对比梯度

---

## 四、确定性与可复现性基础设施

### 4.1 Rerun 状态机

- **文件**: `megatron/core/rerun_state_machine.py`
- **模式**: `DISABLED` / `VALIDATE_RESULTS` / `REPORT_DETERMINISM_STATS`
- **能力**: 逐迭代重放，NaN 归因，确定性统计报告，RNG 状态保存/恢复

### 4.2 Batch-Invariant 内核

- **文件**: `megatron/core/transformer/custom_layers/batch_invariant_kernels.py`
- **功能**: 替换 `aten::mm`, `aten::addmm`, `aten::_log_softmax`, `aten::mean.dim` 及 TE 内核为 batch size 无关的 Triton 实现
- **启用**: `--batch-invariant-mode` CLI 参数

### 4.3 SSM 确定性

- **文件**: `megatron/core/ssm/ops/determinism.py`
- **功能**: Mamba/SSM Triton 内核的确定性模式控制

### 4.4 MoE Router Replay

- **文件**: `megatron/core/transformer/moe/router_replay.py`
- **功能**: 录制 (`RECORD`) / 回放 (`REPLAY_FORWARD`, `REPLAY_BACKWARD`) MoE top-k 路由决策
- **API**: `get_recorded_data()` 提取路由张量，`set_replay_data()` 注入回放数据

---

## 五、Config Logger（构造参数与推理 IO Dump）

- **文件**: `megatron/core/config_logger.py`
- **触发**: 设置 `config.config_logger_dir` 为非空路径
- **记录内容**:
  - 模型构造参数（JSON）
  - 每次 forward 的 `input_ids`, `position_ids`, `attention_mask`, `logits`（`.pth`）
- **支持模型**: GPTModel, BertModel, T5Model, HybridModel, LlavaModel, CLIPViTModel 等

---

## 六、性能基线对比

| 文件 | 用途 |
|------|------|
| `tests/performance_tests/shell_test_utils/compare_to_baseline.py` | 推理性能对比（throughput、latency） |
| `tests/performance_tests/test_cases/*/baseline_values.json` | 性能基线（GPT-583M, GPT-16B, Hybrid-2B, NanoV3-3B） |
| `tests/functional_tests/test_cases/common/moe_perf/baseline.json` | MoE 层性能基线（2% latency budget） |

---

## 七、跨框架参考实现

| 文件 | 用途 |
|------|------|
| `examples/inference/llama_mistral/huggingface_reference.py` | HuggingFace 推理参考脚本，用于手动对比 |
| `tests/unit_tests/models/test_dsa_gpt_mamba_equivalence.py` | GPT / HybridModel(Mamba) 自动化 logprob 对比 |

---

## 八、跨框架精度对齐实践指南

### 8.1 Loss 曲线级对齐（最简单）

```bash
# 1. 运行 Megatron 训练
torchrun ... pretrain_gpt.py --tensorboard-dir /path/to/tb_logs ...

# 2. 提取 golden values
python tests/functional_tests/python_test_utils/get_test_results_from_tensorboard_logs.py \
  --logs-dir /path/to/tb_logs \
  --output-path golden_values.json

# 3. 在自研框架中对比逐 step loss
```

### 8.2 逐层张量级对齐（最精确）

```bash
# 运行 Megatron，dump 第 1 步的所有数据
torchrun ... pretrain_gpt.py \
  --save-activations-interval 1 \
  --save-dgrads-interval 1 \
  --save-wgrads-interval 1 \
  --save-params-interval 1 \
  --save /path/to/dump_dir ...

# 产出结构：
# /path/to/dump_dir/activations/iter_0000001/mp_rank_00.pth
# /path/to/dump_dir/dgrads/iter_0000001/mp_rank_00.pth
# /path/to/dump_dir/wgrads/iter_0000001/mp_rank_00.pth
# /path/to/dump_dir/params/iter_0000001/mp_rank_00.pth

# 在自研框架中逐层 torch.testing.assert_close()
```

### 8.3 优化器状态级对齐

```bash
# 使用 Adam beta1=0, beta2=0 暴露原始梯度
torchrun ... pretrain_gpt.py \
  --adam-beta1 0 --adam-beta2 0 \
  --save-interval 1 ...

# 使用 test_optimizer_grads_match.py 的方法论对比
python tests/functional_tests/python_test_utils/test_optimizer_grads_match.py \
  --checkpoint-dirs /path/to/ckpt1 /path/to/ckpt2
```

---

## 九、当前局限与建议

### 局限

1. **无外部导出封装**: 所有工具面向 Megatron 内部 CI，缺少面向外部框架的统一 API
2. **路径耦合**: dump 路径组织与 Megatron 并行策略深度绑定（tp_rank / pp_rank / ep_rank）
3. **模块命名**: activation_logging 中的模块名遵循 Megatron 内部命名约定，外部框架需要建立映射
4. **数据格式**: `.pth` 是 PyTorch 原生格式，便于 PyTorch 框架对接，但非 PyTorch 框架需转换

### 建议

如需为自研框架构建精度对齐工具，建议在 Megatron 现有基础设施上编写轻量 wrapper：

1. 封装 dump 命令行为单一脚本，接收模型配置，输出标准化目录结构
2. 编写 `.pth` 到通用格式（如 NumPy `.npy` 或 SafeTensors）的转换工具
3. 建立 Megatron 模块名到自研框架层名的映射表
4. 提供逐层 assert_close 的对比框架，支持可配置容差

---
---

# 第二部分：自动化评测 Harness + Bit-for-Bit Replication 可行性深度分析

> 终极目标：(1) 从 Megatron 中构建自动化评测 Harness，将「跑对了」「跑快了」变成机器可判断的标准；(2) 在 Harness 约束下构建与 Megatron 逐比特一致的版本。

## 总体可行性判定

| 维度 | Phase 1: Harness 构建 | Phase 2: Bit-for-Bit |
|------|----------------------|----------------------|
| 计算图完整性 | **YELLOW** — DAG 可枚举，但需固定所有后端/配置 | **YELLOW** — 必须使用 `local` 后端，禁用所有 fusion |
| 并行策略 | **GREEN** — 可从任意配置采集 ground truth | **RED** — NCCL 非确定性阻止多卡 bit-exact；单卡可行 |
| 混合精度 | **YELLOW** — 精度边界在代码中有据可查 | **YELLOW** — 必须精确复现 FP32 累积和 loss scaling |
| Harness 数据点 | **YELLOW** — 基础设施良好，attention 内部需新增 hook | **GREEN** — 现有 param/grad/activation 保存已足够对比 |
| 外部依赖 | **RED** — cuBLAS / Flash Attention 是黑盒 | **RED** — 不控制库版本+配置就无法保证 bit-exact GEMM |
| Checkpoint 格式 | **GREEN** — 结构良好，ShardedTensor 元数据完整 | **GREEN** — 可在任意框架通过标准 PyTorch 加载 |

---

## 十、RNG 状态管理与确定性种子传播

### 10.1 种子架构

**入口**: `megatron/training/initialize.py:381-403` (`_set_random_seed`)

种子派生逻辑：
```
base_seed = user_seed + (100 * pipeline_parallel_rank)
if data_parallel_random_init:
    base_seed += (10 * data_parallel_rank)
```

三套 RNG 系统被统一播种：
- `random.seed(seed)` — Python 标准库
- `np.random.seed(seed)` — NumPy
- `torch.manual_seed(seed)` — PyTorch CPU

### 10.2 CUDA RNG: CudaRNGStatesTracker

**文件**: `megatron/core/tensor_parallel/random.py:216-333`

通过 `model_parallel_cuda_manual_seed`（同文件 466-484 行）创建四个独立 CUDA RNG 状态：

| RNG 状态名 | 种子派生 | 用途 |
|------------|----------|------|
| Default (GPU) | `data_parallel_seed`（=原始种子） | 非 TP dropout，所有 TP rank 相同 |
| `model-parallel-rng` | `seed + 2718 + tp_rank` | TP 感知 dropout，每个 TP rank 不同 |
| `expert-parallel-rng` | `seed + 1024 + 100*ep_rank + etp_rank` | MoE 专家层 dropout |
| `data-parallel-rng` | `data_parallel_seed` | 数据并行特定操作 |

**关键机制**: `fork()` 上下文管理器（297-333 行）原子性保存/恢复 CUDA RNG 状态，确保 fork 内部操作推进指定 RNG 状态，同时保持默认状态不变。

### 10.3 Checkpoint 中的 RNG 状态

**文件**: `megatron/training/checkpointing.py:371-407`

五种 RNG 状态按 rank 保存：Python `random`、NumPy、PyTorch CPU、CUDA、`rng_tracker_states` 字典。按 `(pp_rank, tp_rank)` 分片，`dp_rank` 作为副本 ID。

### 10.4 RNG 确定性评估

**结论**: RNG 在给定相同 `{seed, parallelism_config, consumed_samples}` 的条件下**完全确定**。种子已 checkpoint、可恢复。但改变 `use_cpu_initialization`（True vs False）会因 CPU/CUDA RNG 序列不同而产生不同的初始权重。

---

## 十一、非确定性操作的完整清单

### 11.1 `--deterministic-mode` 标志的效果链

**入口**: `megatron/training/arguments.py:1529-1537`

启用后触发的断言和配置：
1. 断言 Flash Attention **未使用**（`assert not args.use_flash_attn`）
2. 断言 fused cross-entropy **未使用**
3. 要求 `NCCL_ALGO` 环境变量为 `["Tree", "Ring", "CollnetDirect", "CollnetChain", "^NVLS"]` 之一
4. 调用 `torch.use_deterministic_algorithms(True)`

### 11.2 确定性模式在代码库中的传播效果

| 影响位置 | 文件 | 效果 |
|----------|------|------|
| VocabParallelEmbedding | `tensor_parallel/layers.py:298-302` | 使用直接索引代替 `F.embedding()`（后者 backward 非确定） |
| MoE token 反排列 | `transformer/moe/moe_utils.py:517-530` | 从 `scatter_add_`（非确定）切换到 `index_add_`（确定） |
| MoE 路由概率 | `transformer/moe/moe_utils.py:823-838` | 使用 `index_put_(accumulate=False)` 代替 `scatter` |
| TE Attention | `extensions/transformer_engine.py:1566-1572` | 验证 `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` |
| SSM/Mamba | `core/ssm/ops/determinism.py` | 使用 per-tile workspace 确保 Triton 确定性归约 |
| Gated Delta Net | `core/ssm/gated_delta_net.py:966` | 回退到 torch-native 分块实现（FLA 不确定） |

### 11.3 TF32 与 cuBLAS 工作空间配置（关键缺失！）

**Megatron 代码库中完全缺失的设置**：

```python
# 以下三项 Megatron 未显式设置，但 bit-for-bit 必需：
torch.backends.cuda.matmul.allow_tf32 = False      # TF32 改变累积精度
torch.backends.cudnn.allow_tf32 = False             # cuDNN TF32
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # cuBLAS 确定性所需
os.environ["PYTHONHASHSEED"] = "0"                  # Python hash 确定性
```

`torch.use_deterministic_algorithms(True)` 隐式强制 cuDNN 确定性算法，但**不会**自动禁用 TF32。

---

## 十二、Batch-Invariant 内核深度分析

**文件**: `megatron/core/transformer/custom_layers/batch_invariant_kernels.py`（1020 行）

### 12.1 替换的操作

| 原始操作 | 替换实现 | 机制 |
|----------|----------|------|
| `aten::mm` | `mm_batch_invariant` | Persistent Triton matmul，固定 block size |
| `aten::addmm` | `addmm_batch_invariant` | Persistent Triton matmul + bias |
| `aten::_log_softmax` | `_log_softmax_batch_invariant` | 逐行 Triton kernel |
| `aten::mean.dim` | `mean_batch_invariant` | Triton reduction kernel |
| TE `general_gemm` | `matmul_persistent` | Monkey-patch 绕过 cuBLAS |
| TE `RMSNorm.forward` | 自定义实现 | 类级别替换 |

### 12.2 关键约束与限制

- **仅覆盖前向传播**: backward 中的 `BatchInvariantTEGemmFn.backward`（775-827 行）使用标准 `matmul` 而非 persistent kernel
- **不支持 FP8**: `_is_supported_dtype_for_bik` 仅支持 float16/bfloat16/float32
- **要求 Flash Attention**: `attention_backend == AttnBackend.flash` 且强制 `num_splits=1`
- **显著性能损失**: 文档明确警告 "This will significantly affect speed of training and inference"

### 12.3 Batch-Invariant 对 Bit-for-Bit 的意义

该机制确保**相同输入**在**不同 batch 组成**下产生 bit-identical 的**前向**输出。但 backward pass 不保证，因此完整训练步骤仍可能因 batch 大小不同而产生不同梯度。

---

## 十三、Attention 实现的多路径问题（关键 BLOCKER）

### 13.1 五种 Attention 后端

**文件**: `megatron/core/transformer/attention.py:58-106`

Megatron 在 import 时按优先级动态选择：

1. **Flash Attention 4** (`flash_attn.cute`）— 85-88 行
2. **Flash Attention 3** (`flash_attn_3` / `flashattn_hopper`）— 64-82 行
3. **Flash Attention 2** (`flash_attn`）— 103-106 行
4. **Flash MLA** (`flash_mla`）— 92-98 行（MLA decode 专用）
5. **TE DotProductAttention** (`TEDotProductAttention`）— 1452 行

每种后端使用不同 CUDA kernel、不同 tile 策略、不同归约顺序。**即使同一后端的 minor 版本差异也会改变结果**。

### 13.2 Softmax 的四条代码路径

**文件**: `megatron/core/fusions/fused_softmax.py:100-342`

| 路径 | 触发条件 | 精度行为 |
|------|----------|----------|
| `ScaledUpperTriangMaskedSoftmax` | Causal mask + 对齐约束满足 | Fused CUDA kernel，FP16 输入 |
| `ScaledMaskedSoftmax` | 通用 mask + 对齐约束满足 | Fused CUDA kernel，FP16 输入 |
| `ScaledSoftmax` | 无 mask + 对齐约束满足 | Fused CUDA kernel，FP16 输入 |
| `forward_torch_softmax` | 对齐约束不满足（静默回退！） | PyTorch fallback，可 FP32 upcast |

**关键**: 回退是**静默的** — `is_kernel_available`（238 行）检查 `sk ∈ [17,4096]`, `sq % 4 == 0`, `sk % 4 == 0`, `attn_batches % 4 == 0`，不满足则直接走 PyTorch 路径，产生不同数值。

### 13.3 Flash Attention Backward 的非确定性

**直接证据**: `megatron/core/distributed/param_and_grad_buffer.py:328-347`

```python
tolerance=0.001,  # 0.1% tolerance to account for non-deterministic FA backward
```

代码注释明确承认 Flash Attention backward 是非确定性的，梯度验证允许 0.1% 容差。这是训练步骤无法 bit-exact 的核心原因之一。

---

## 十四、Loss 计算的并行-串行非等价性（关键 BLOCKER）

### 14.1 Vocab-Parallel Cross-Entropy

**文件**: `megatron/core/tensor_parallel/cross_entropy.py:122-189`

计算流程：
1. logits 转 FP32（29 行）
2. **每个 TP rank** 本地计算 max → AllReduce MAX → 减去全局 max
3. 本地 exp + sum → AllReduce SUM
4. `loss = log(sum_exp) - predicted_logit`

**为什么不等价于串行**：
- max 按分区计算再归约，如果真正的 max 跨分区分布，减法 `logits -= max` 产生的中间 FP32 值不同
- exp 之和按分区累加再 AllReduce，浮点加法非结合性，`sum_local_0 + sum_local_1 ≠ sum_sequential`

**结论**: 对于**固定** TP 配置，结果跨运行确定；但改变 TP size 会改变 loss 值。

### 14.2 Fused Cross-Entropy 的 BF16 梯度硬编码

**文件**: `megatron/core/fusions/fused_cross_entropy.py:82`

```python
grad_input = grad_input.to(torch.bfloat16)  # 硬编码！
```

Fused 变体的 backward 始终返回 BF16 梯度；非 fused 变体返回 FP32 梯度。复现框架必须知道使用的是哪个变体。

---

## 十五、Optimizer 的分片依赖性（关键 BLOCKER）

### 15.1 FusedAdam 选择优先级

**文件**: `megatron/core/optimizer/distrib_optimizer.py:21-35`

按优先级选择：
1. `transformer_engine.pytorch.optimizers.FusedAdam`
2. `apex.optimizers.FusedAdam`
3. `torch.optim.Adam`

三种实现使用不同的 CUDA kernel / 内存访问模式，FP32 结果可能因指令排序不同而**微小不同**。

### 15.2 Distributed Optimizer 的 DP 分片依赖

**文件**: `megatron/core/optimizer/distrib_optimizer.py:102-186`

每个 DP rank 仅更新参数的一个连续切片。改变 DP size 会改变分片方式，进而导致：
- 不同 DP rank 处理不同梯度子集
- AllGather 重构完整参数时通信模式不同
- 梯度裁剪范数计算跨越不同子集

**结论**: 相同模型在不同 DP 配置下产生不同训练轨迹。

---

## 十六、`@jit_fuser` 装饰器的版本依赖（BLOCKER）

**文件**: `megatron/core/jit.py:7-33`

| PyTorch 版本 | jit_fuser 行为 | 影响 |
|-------------|----------------|------|
| >= 2.2 | `torch.compile` | 优化 pass 可能重排浮点操作 |
| < 2.2 | `torch.jit.script` | JIT 编译，不同优化策略 |
| 禁用时 | 无操作 | eager 模式 |

该装饰器应用于所有 fused 激活函数（bias_gelu, swiglu, bias_dropout_add）、L2Norm、output_gate、fused_cross_entropy。不同 PyTorch 版本的 `torch.compile` 后端产生不同的 FP 指令序列。

---

## 十七、完整的非确定性源清单

### BLOCKER 级（将导致 bit-level 发散，无法轻易修复）

| # | 发现 | 位置 | 影响 |
|---|------|------|------|
| B1 | 5 种 attention 后端在 import 时按安装包动态选择 | `attention.py:58-106` | 不同后端 = 不同数值 |
| B2 | Softmax 4 条路径按形状约束静默回退 | `fused_softmax.py:238` | 形状不同 = 走不同路径 |
| B3 | Flash Attention backward 非确定 | `param_and_grad_buffer.py:328` | 梯度 0.1% 容差 |
| B4 | GELU tanh 近似 vs erf（Megatron 用 tanh） | `fused_bias_gelu.py:19` | 多数其他框架默认 erf |
| B5 | 3 种 SwiGLU 激活路径 | `mlp.py:260-335` | TE/fused/unfused 各不同 |
| B6 | Vocab-parallel CE 与 sequential CE 不等价 | `cross_entropy.py:122-189` | 改 TP size = 改 loss 值 |
| B7 | Fused CE 硬编码 BF16 梯度 cast | `fused_cross_entropy.py:82` | 与非 fused 版梯度精度不同 |
| B8 | FusedAdam 三种实现优先级选择 | `distrib_optimizer.py:21-35` | CUDA kernel 差异 |
| B9 | DP 分片改变 optimizer 更新 | `distrib_optimizer.py:102-186` | 改 DP size = 改训练轨迹 |
| B10 | `@jit_fuser` 按 PyTorch 版本变化 | `jit.py:7-33` | compile vs script vs eager |
| B11 | 3+ LayerNorm 实现（PyTorch/Apex/TE） | `torch_norm.py` / `fused_layer_norm.py` | 不同归约策略 |
| B12 | `torch.einsum` 在 MLA/Mamba/DSA 中使用 | 多个文件 | cuBLAS 非确定性 |
| B13 | MoE TopK tie-breaking | `moe_utils.py:620` | GPU 架构差异 |
| B14 | 3 种 fused softmax CUDA 扩展 | `fused_softmax.py` | 不可替代的黑盒 kernel |
| B15 | Apex fused LayerNorm CUDA | `fused_layer_norm.py:16-27` | warp 归约策略不可配置 |

### CONTROLLABLE 级（有控制手段，但须显式配置）

| # | 发现 | 控制方式 |
|---|------|----------|
| C1 | Flash Attention `num_splits` 自动调优 | `batch_invariant_mode=True` 强制 `num_splits=1` |
| C2 | cuBLAS GEMM 非确定性 | `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| C3 | TE 非确定性算法 | `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` + `deterministic_mode` |
| C4 | Dropout RNG 按 TP rank fork | 复现相同 seed + fork 逻辑 |
| C5 | FP32 reduce-scatter 累积 | `reduce_scatter_with_fp32_accumulation=True` |
| C6 | NCCL 归约顺序 | `NCCL_ALGO=Tree` (或 Ring) |
| C7 | Fused vs unfused RoPE | `apply_rope_fusion=False` |
| C8 | FP8 激活存储 | 禁用 `fp8_input_store` |
| C9 | MoE token dispatcher 变体 | 固定 dispatcher 类型 |
| C10 | Batch-invariant Triton matmul | `batch_invariant_mode=True` |

### TRANSPARENT 级（确定性，可直接复现）

| # | 发现 | 位置 |
|---|------|------|
| T1 | L2Norm FP32 上转 | `torch_norm.py:101` |
| T2 | 梯度 scaling 在通信前 | `param_and_grad_buffer.py:607` |
| T3 | 梯度裁剪在 AllReduce 后 | `optimizer.py:628-636` |
| T4 | FP32 master weights copy-back | `optimizer.py:680-700` |
| T5 | Zero-centered gamma | `fused_layer_norm.py:133` |
| T6 | 数据加载完全确定 | `gpt_dataset.py:381-567` |
| T7 | 权重初始化确定（固定配置下） | `tensor_parallel/layers.py:151-194` |

---

## 十八、Harness 构建的数据点缺口分析

### 18.1 现有采集能力

| 数据点 | 已有 | 文件 |
|--------|------|------|
| 逐层前向激活（Linear 类） | YES | `activation_logging.py` |
| 逐层反向梯度 | YES | `dgrad_logging.py` |
| 权重梯度 | YES | `training.py:2162` |
| 模型参数快照 | YES | `training.py:2162` |
| MoE 路由 token 分配 | YES | `activation_logging.py` TPE 模式 |
| Loss / num-zeros / mem | YES | Golden Values 系统 |
| 模型构造参数 | YES | `config_logger.py` |
| Input IDs / logits | YES | `config_logger.py` |
| Optimizer state | YES | Checkpoint |
| RNG state | YES | Checkpoint |

### 18.2 缺失的关键数据点（构建完整 Harness 必需）

| 缺失数据点 | 重要性 | 新增工作量 |
|------------|--------|-----------|
| **Attention scores**（raw Q·K^T 矩阵） | 高 — 确认注意力计算正确性 | ~30 行 hook |
| **Post-softmax attention 概率** | 高 — 验证 softmax 精度路径 | ~30 行 hook |
| **LayerNorm/RMSNorm 统计量**（mean/variance/RMS） | 中 — 验证归一化实现 | ~20 行 hook |
| **残差连接值**（逐层 residual stream） | 中 — 追踪梯度流 | ~40 行 hook |
| **逐层 hidden states** | 高 — 端到端逐层对比 | ~50 行 hook |
| **Per-layer activation gradients** | 高 — backward 逐层验证 | ~50 行 hook |
| **Loss scaling 历史**（DynamicGradScaler 状态） | 低 — 调试 overflow | 已 checkpoint，需 per-iter log |
| **Optimizer momentum/variance** per-iter | 中 — 验证 optimizer 一致性 | ~20 行 log |

**好消息**: 现有 `_register_hooks()` 基础设施支持扩展。可以为 `DotProductAttention`、normalization 层、`TransformerLayer` 注册新 hook，总代码量约 200-300 行。

---

## 十九、Checkpoint 作为跨框架契约

### 19.1 Checkpoint 内容

来自 `checkpointing.py:1008-1054`：

| 字段 | 内容 |
|------|------|
| `state_dict['args']` | 全部训练参数（Namespace） |
| `state_dict['checkpoint_version']` | 格式版本（当前 3.0） |
| `state_dict['model']` | 完整模型 state dict |
| `state_dict['optimizer']` | Optimizer state（FP32 master weights, momentum, variance） |
| `state_dict['rng_state']` | 按 `(pp_rank, tp_rank)` 分片的 RNG 状态 |
| `state_dict['iteration']` | 训练迭代计数器 |
| `state_dict['consumed_train_samples']` | 数据消费追踪 |

### 19.2 ShardedTensor 元数据

Distributed checkpointing 的 `ShardedTensor`（`megatron/core/dist_checkpointing/mapping.py:52`）提供完整的分片规格：

- `key`: 全局唯一标识符
- `global_shape`: 完整未分片形状
- `global_offset`: 此分片在全局空间中的位置
- `axis_fragmentations`: 每个轴如何分区
- `replica_id`: 副本信息

**评估**: 足以在另一个框架中重构完整的未分片权重。参数名遵循可预测的层级结构：`decoder.layers.{N}.self_attention.linear_qkv.weight` 等。

---

## 二十、实现 Bit-for-Bit Replication 的必要条件清单

### 20.1 最大可复现性的配置组合

```bash
# CLI 参数
--deterministic-mode                    # 启用所有确定性保障
--no-flash-attn                         # 禁用 Flash Attention（enforced by assertion）
--batch-invariant-mode                  # 前向 batch invariance
--attention-backend unfused             # 最安全的 attention 后端
--transformer-impl local               # 不依赖 TE
--no-bias-gelu-fusion                   # 避免 fused GELU 路径分叉
--no-bias-dropout-fusion                # 避免 fused dropout 路径分叉

# 环境变量（Megatron 不自动设置，但必需）
export NCCL_ALGO=Tree
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0

# PyTorch 设置（需在初始化代码中手动添加）
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

### 20.2 运行时约束

- **相同 GPU 卡数和并行拓扑**（TP, PP, DP, EP, CP 大小）
- **相同 CUDA / cuDNN / NCCL 版本**
- **相同 GPU 型号**（不同 GPU 架构有不同舍入行为）
- **相同 `consumed_samples` 和 `random_seed`**
- **相同 micro-batch size**（即使有 batch_invariant_mode，backward pass 不保证不变）
- **相同 PyTorch 版本**（影响 `@jit_fuser` 行为）

### 20.3 推荐的实施路线

#### Phase 1: Harness 构建

1. **锁定参考配置**: `transformer_impl="local"`, `attention_softmax_in_fp32=True`, `deterministic_mode=True`, `batch_invariant_mode=True`, **TP=PP=DP=1**。消除外部库非确定性，产出可复现的单卡 ground truth。

2. **扩展 activation logging**: 为 `DotProductAttention`、normalization 层新增 hook，捕获 Q/K/V 投影、attention scores、softmax 输出。现有 `_register_hooks()` 基础设施支持，约 200-300 行新增代码。

3. **逐迭代状态日志**: 记录 loss_scale, grad_norm, learning_rate, optimizer_step_count。这些值在 `train_step()` 中已可用，但未全部持久化。

4. **计算指纹**: 使用 `config_logger_dir` 机制 dump 完整的 `TransformerConfig` 和 `ModuleSpec` 树，作为 Harness 的「契约」定义。

#### Phase 2: Bit-for-Bit Replication

1. **限定单卡**: TP=PP=DP=1 是唯一能实现 bit-for-bit 的配置。多卡引入的 NCCL 非确定性无法消除。

2. **使用 `local` 后端**: `get_gpt_layer_local_spec()`（`gpt_layer_specs.py:466`）提供完全 MCore 内部实现，不依赖 TE。这是最干净的复现目标。

3. **精确复现精度管线**: `Float16Module` 中的 cast 边界、optimizer 中的 FP32 累积、FP32 softmax/cross-entropy — 必须以完全相同的顺序复现。

4. **Checkpoint 作为初始化契约**: 通过 `ShardedTensor` 元数据加载 Megatron checkpoint，用 `axis_fragmentations` 和 `global_offset` 重构全局张量。

5. **逐层对比验证**: 使用 Harness dump 的逐层激活/梯度数据，在复现框架中逐层 `torch.testing.assert_close(atol=0, rtol=0)` 验证。

---

## 二十一、最终结论

### Phase 1（Harness）: 完全可行

Megatron 已有 ~80% 的 Harness 基础设施（Golden Values、逐层 dump、config logger、确定性模式）。缺失的 ~20%（attention 内部、normalization 统计、逐层 hidden states）可通过扩展现有 hook 系统在 200-300 行代码内补齐。

### Phase 2（Bit-for-Bit）: 有条件可行

| 条件 | 可行性 |
|------|--------|
| 单卡 + `local` 后端 + 全部确定性配置 | **可行** — 前向 + 反向 + optimizer step 均可 bit-exact |
| 单卡 + TE 后端 + Flash Attention | **不可行** — FA backward 非确定，TE kernel 不透明 |
| 多卡（任意并行策略） | **不可行** — NCCL 归约顺序非确定，改变并行配置改变数值 |
| 跨 GPU 架构（A100 → H100） | **不可行** — 不同硬件有不同 FP 舍入行为 |

**核心洞察**: Bit-for-bit replication 是一个**配置空间受限**的目标。在 `{单卡, local 后端, 确定性模式, 相同 PyTorch/CUDA 版本, 相同 GPU 型号}` 这个约束集合内，Megatron 现有基础设施**足以支撑** bit-exact 复现。超出此约束集合，物理定律（浮点非结合性 + 硬件差异）使 bit-exact 成为不可能。

**推荐策略**: 先在受限配置下实现 bit-exact，建立正确性基线后，再逐步放松约束（启用 TE、多卡、FP8），转为 approximate 对齐（`rtol=1e-5` 级别），利用 Megatron 现有的 `ApproximateTest` 框架进行回归监控。
