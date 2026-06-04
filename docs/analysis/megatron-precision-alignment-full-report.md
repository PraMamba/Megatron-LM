# Megatron-LM 训练精度对齐体系源码与 Commit History 深度分析

## 0. Executive Summary

| 项目名称 | Megatron-LM (NVIDIA) |
|----------|---------------------|
| **总体判断** | **完整** — 业界最成熟的分布式训练精度对齐基础设施 |
| **最强能力** | Golden Values CI 回归系统（900+ JSON 文件 × 3 硬件平台）+ 理论驱动的梯度一致性验证（Theorem 5.3）+ Rerun 状态机故障归因 |
| **最大短板** | 缺少跨并行策略 loss 等价测试（TP=1 vs TP=2 收敛对比）、缺少跨精度容差表征（FP32 vs BF16）、缺少自动化精度回归二分工具 |
| **最值得借鉴的源码模块** | `tests/functional_tests/python_test_utils/common.py`（Golden Values 框架）、`megatron/core/rerun_state_machine.py`（故障归因）、`megatron/core/tensor_parallel/random.py`（分布式 RNG 追踪器）、`megatron/core/transformer/custom_layers/batch_invariant_kernels.py`（batch 不变性内核） |
| **最值得研究的 commits** | `ac08742c9`（deterministic mode）、`cf8435617`（rerun state machine）、`74bec5bed`（gradient comparison test + Theorem 5.3）、`bb216765d`（FP32 reduce-scatter）、`28802670f`（首个非确定性修复） |
| **是否适合作为训练精度对齐基础设施参考** | **强烈推荐** — 是已知开源项目中最完整的参考实现 |

---

## 1. 项目训练流程与精度相关架构总览

### 1.1 训练主入口

七个 `pretrain_*.py` 入口脚本，核心是 `pretrain_gpt.py`。统一调用 `megatron.training.training.pretrain()`（`training.py:1029`），流程：

1. `initialize_megatron()` → 初始化分布式、RNG、加载 checkpoint
2. `setup_model_and_optimizer()` → `get_model()` + `get_megatron_optimizer()`
3. `train()` 主循环 → 每迭代调用 `train_step()`

### 1.2 配置系统

精度相关参数分布在 `megatron/training/arguments.py` 和 `megatron/training/config/training_config.py`（dataclass 迁移）：

| 类别 | 关键参数 |
|------|----------|
| 混合精度 | `--fp16`, `--bf16`, `--fp8-format`, `--fp8-recipe`, `--attention-softmax-in-fp32`, `--accumulate-allreduce-grads-in-fp32`, `--grad-reduce-in-bf16`, `--main-grads-dtype`, `--exp-avg-dtype` |
| 确定性 | `--deterministic-mode` → 自动启用 `torch.use_deterministic_algorithms(True)` + 禁止 Flash Attention + 要求 `NCCL_ALGO` |
| 种子 | `--seed` → `seed + 100×pp_rank [+ 10×dp_rank]`，三套 CUDA RNG tracker |
| Loss Scaling | `--loss-scale`, `--initial-loss-scale`(2^32), `--min-loss-scale`(1.0), `--loss-scale-window`(1000), `--hysteresis`(2) |
| 张量 dump | `save_activations_interval`, `save_wgrads_interval`, `save_dgrads_interval`, `save_params_interval`（training_config.py:381-393） |

### 1.3 train_step() 流程

```
train_step() [training.py:2162]
├── rerun_state_machine.should_run_forward_backward()  # 外层重放循环
├── zero_grad_buffers + optimizer.zero_grad
├── [可选] enable_activation_logging / enable_dgrad_logging
├── forward_backward_func()  # 调度到 1F1B / interleaved 等 schedule
├── [可选] save_activations / save_dgrads / save_wgrads / save_params
├── optimizer.step()
│   ├── prepare_grads()  # fp16 grad → fp32 main_grad
│   ├── _unscale_main_grads_and_check_for_nan()
│   ├── clip_grad_norm()
│   └── step_with_ready_grads()  # FusedAdam step
└── loss all-reduce across DP
```

### 1.4 混合精度边界

- **输入边界**: `Float16Module.forward()` 在首个 PP stage 调用 `fp32_to_float16()`
- **输出边界**: 最后一个 PP stage 调用 `float16_to_fp32()`
- **梯度边界**: `MixedPrecisionOptimizer.prepare_grads()` 将 fp16/bf16 梯度拷贝为 fp32 main_grad
- **Softmax**: `attention_softmax_in_fp32=True`（默认）强制 FP32 计算
- **Cross-Entropy**: `vocab_parallel_logits.float()` 始终 upcast 到 FP32
- **Loss 聚合**: `losses.view(-1).float()` 显式 upcast 后求和

### 1.5 分布式梯度同步

`finalize_model_grads()` (`megatron/core/distributed/finalize_model_grads.py:445`) 顺序：
1. DP reduce（all-reduce 或 reduce-scatter）
2. TP sequence-parallel all-reduce（LayerNorm 梯度）
3. Embedding 梯度跨 PP stage all-reduce
4. [可选] FP32 累积 reduce-scatter（`reduce_scatter_with_fp32_accumulation.py`）

### 1.6 Checkpoint 保存内容

`checkpointing.py:495` 保存:
- `model` state_dict + `optimizer` state（含 FP32 master weights, momentum, variance）
- RNG 五元组: `{random, np, torch, cuda, cuda_rng_tracker_states}`
- `iteration`, `consumed_train_samples`, `num_floating_point_operations_so_far`
- Rerun state machine state
- `checkpoint_version = 3.0`

---

## 2. 精度对齐能力矩阵

| 能力项 | 是否具备 | 源码证据 | Commit/PR 证据 | 成熟度 | 备注 |
|--------|---------|----------|---------------|--------|------|
| 配置一致性扫描 | 部分 | `config_logger.py` dump 构造参数 | — | 2 | 无自动 diff 工具 |
| 随机种子/RNG 控制 | **完整** | `initialize.py:381`, `random.py:216-515` | `28802670f`, `bbc6dc11e` | **4** | 三套 CUDA tracker + checkpoint |
| 数据加载顺序确定性 | **完整** | `gpt_dataset.py:381-567`, `data_samplers.py:115` | — | **4** | NumPy RandomState + 确定性采样 |
| 初始权重一致性 | **完整** | `layers.py:151-194` CPU/GPU 初始化 | — | **4** | 需固定 `use_cpu_initialization` |
| 单步 forward loss 对齐 | **完整** | Golden Values + `DeterministicTest(rtol=0)` | `5e56a70e8` | **4** | 900+ golden JSON 文件 |
| activation dump/compare | **完整** | `activation_logging.py`, `save_grads()` | `8be1e79d1` (2026-04) | **3** | dump 有，自动 compare 工具缺失 |
| gradient dump/compare | **完整** | `dgrad_logging.py`, `test_optimizer_grads_match.py` | `dbde759da` (2026-01), `74bec5bed` (2025-09) | **4** | Theorem 5.3 理论容差 |
| optimizer state 对齐 | **完整** | `test_optimizer_grads_match.py`, `test_optimizer.py:736` | `74bec5bed` | **4** | `exp_avg` 跨配置对比 |
| scheduler/lr curve 对齐 | 间接 | Golden Values 追踪 `iteration-time` | — | 2 | 无独立 lr 对比工具 |
| loss curve golden regression | **完整** | `common.py:179`, 900+ JSON | 40+ golden update commits | **4** | 核心能力 |
| mixed precision 对齐 | **完整** | `Float16Module`, `MixedPrecisionOptimizer`, FP8/FP4 | `972553db3`, `dab772382` | **4** | FP4/FP8/FP16/BF16/FP32 全覆盖 |
| FP16/BF16/FP8 数值稳定性 | **完整** | `DynamicGradScaler`, `reduce_scatter_with_fp32_accumulation` | `bb216765d` | **4** | 动态 loss scaling + FP32 累积 |
| TF32 控制 | 部分 | 测试中设 `allow_tf32=False`，训练代码未显式设置 | — | 2 | 已知缺口 |
| NaN/Inf/overflow 检测 | **完整** | `optimizer.py:524`, `grad_scaler.py`, `rerun_state_machine.py` | `d66807759`, `0b5e3ae5f` | **4** | per-iter found_inf + 跨 DP all-reduce |
| checkpoint resume 一致性 | **完整** | 106 个 `ckpt-resume` 功能测试 | `5f691d924`, `ff44704a7` | **4** | DeterministicTest 精确匹配 |
| data parallel correctness | **完整** | `test_distributed_data_parallel.py`, golden values | — | **3** | 间接通过 golden values 覆盖 |
| tensor parallel correctness | **完整** | `test_optimizer_grads_match.py`, `gpt3_mcore_reruns_resume_check_grads` | `74bec5bed` | **4** | Theorem 5.3 跨 TP 梯度对比 |
| pipeline parallel correctness | 部分 | Golden values 覆盖 PP=2/4/8 配置 | — | 3 | 无独立 PP correctness 测试 |
| sequence parallel correctness | 间接 | 通过 TP>1 测试隐式覆盖 | — | 2 | 无独立 SP 测试 |
| expert parallel / MoE correctness | 部分 | `test_moe_layer_discrepancy.py`, `test_aux_loss.py` | `f93a01650` | 3 | dispatcher 等价测试 |
| collective communication correctness | **完整** | `test_reduce_scatter_with_fp32_accumulation.py` | `bb216765d` | **3** | FP32 累积 vs native 对比 |
| CI 精度回归测试 | **完整** | `.gitlab/stages/04.functional-tests.yml`, `.github/workflows/cicd-main.yml` | 大量 CI commits | **4** | 多硬件 × 多环境 × 多频率 |
| 自动化二分定位能力 | 初步 | `tools/bisect.sh`（存在 bug） | — | 1 | 脚本有 typo，不通用 |
| 跨硬件/跨后端对齐能力 | 结构性 | 每硬件独立 golden values（A100/H100/GB200） | `dabfbc4c6` | 2 | 独立基线，无跨硬件对比 |

---

## 3. 源码证据地图

### 3.1 RNG 与确定性

| 能力 | 文件 | 函数/类 | 关键行号 |
|------|------|---------|----------|
| 全局种子播种 | `megatron/training/initialize.py` | `_set_random_seed()` | 381-403 |
| CUDA RNG tracker | `megatron/core/tensor_parallel/random.py` | `CudaRNGStatesTracker` | 216-333 |
| Per-rank 种子派生 | 同上 | `model_parallel_cuda_manual_seed()` | 433-484 |
| fork/restore 上下文 | 同上 | `fork()` | 297-333 |
| activation checkpointing RNG | 同上 | `CheckpointFunction` | 555-634 |
| 确定性模式入口 | `megatron/training/arguments.py` | — | 1529-1537 |
| SSM 确定性 | `megatron/core/ssm/ops/determinism.py` | `use_deterministic_mode()` | 全文件 |
| Batch-invariant 内核 | `megatron/core/transformer/custom_layers/batch_invariant_kernels.py` | `matmul_kernel_persistent` | 72-151 |
| TE 确定性校验 | `megatron/core/extensions/transformer_engine.py` | — | 1566-1572 |

### 3.2 Golden Values 系统

| 能力 | 文件 | 函数/类 | 关键行号 |
|------|------|---------|----------|
| 数据模型 | `tests/functional_tests/python_test_utils/common.py` | `GoldenValueMetric`, `GoldenValues` | 69-79 |
| TB 提取 | 同上 | `read_tb_logs_as_list()` | 95-159 |
| 对比管线 | 同上 | `pipeline()` | 179-280 |
| 确定性检查 | 同上 | `DeterministicTest` | 52 |
| 近似检查 | 同上 | `ApproximateTest` | 40 |
| 容差阈值注册 | `test_pretraining_regular_pipeline.py` | `CHECK_THRESHOLDS` | 14-23 |
| Golden 生成 | `get_test_results_from_tensorboard_logs.py` | — | 32-82 |
| 统计容差推荐 | `compute_golden_statistics.py` | `compute_recommended_tolerances()` | 467 |
| KL 差异对比 | `compare_golden_values_kl.py` | — | 全文件 |
| Golden 下载 | `download_golden_values.py` | — | 全文件 |

### 3.3 张量 Dump 系统

| 能力 | 文件 | 函数/类 | 关键行号 |
|------|------|---------|----------|
| 前向激活 hook | `megatron/training/activation_logging.py` | `ActivationLogger` | 全文件 |
| 反向梯度 hook | `megatron/training/dgrad_logging.py` | `DataGradLogger` | 52-100 |
| 持久化 | `megatron/training/checkpointing.py` | `save_grads()` | 461-492 |
| 训练循环集成 | `megatron/training/training.py` | `train_step()` | 2162-2299 |
| 配置字段 | `megatron/training/config/training_config.py` | `CheckpointConfig` | 381-394 |

### 3.4 梯度/优化器对比

| 能力 | 文件 | 函数/类 | 关键行号 |
|------|------|---------|----------|
| Theorem 5.3 容差 | `test_optimizer_grads_match.py` | `expected_rel_bound()` | 59-77 |
| 梯度相对误差 | 同上 | `relative_grad_diff()` | 98-110 |
| TP unsharding | 同上 | `unshard_row_parallel_state()` | 144-151 |
| 优化器状态匹配 | 同上 | `test_optimizer_states_match()` | 全文件 |
| bit-exact 优化器测试 | `tests/unit_tests/test_optimizer.py` | — | 736-765 |

### 3.5 NaN/Overflow 检测

| 能力 | 文件 | 函数/类 | 关键行号 |
|------|------|---------|----------|
| Inf 检测 | `megatron/core/optimizer/optimizer.py` | `_unscale_main_grads_and_check_for_nan()` | 524-548 |
| 动态 loss scaling | `megatron/core/optimizer/grad_scaler.py` | `DynamicGradScaler` | 61-165 |
| Rerun 故障归因 | `megatron/core/rerun_state_machine.py` | `RerunStateMachine` | 171-1426 |
| NaN loss 检查 | `megatron/training/training.py` | — | `--no-check-for-nan-in-loss-and-grad` |

---

## 4. Commit / PR / Issue 历史演进时间线

### Timeline 1: 首个非确定性修复

| 字段 | 内容 |
|------|------|
| **时间** | 2023-06-08 |
| **Commit** | `28802670f` |
| **作者** | Jon Barker (jbarker@nvidia.com) |
| **涉及文件** | `megatron/arguments.py`, `megatron/model/language_model.py`, `README.md` |
| **问题背景** | Megatron 训练中 embedding 层存在非确定性，导致相同 seed 的多次运行产生不同 loss |
| **修改内容** | 为 embedding lookup 添加确定性替代实现，绕过 `F.embedding()` 的非确定性 backward |
| **新增测试** | 无独立测试，通过 golden values 间接验证 |
| **影响范围** | 所有使用 VocabParallelEmbedding 的模型 |
| **对精度对齐体系的启发** | **Embedding 层是常见的非确定性源头**。`F.embedding` 的 backward 使用 `scatter_add_`，在 CUDA 上非确定性。解决方案是使用直接索引 `self.weight[masked_input]` 代替 |

### Timeline 2: Embedding 非确定性二次修复

| 字段 | 内容 |
|------|------|
| **时间** | 2023-09-29 |
| **Commit** | `bbc6dc11e` |
| **涉及文件** | `megatron/model/language_model.py` |
| **问题背景** | 首次修复后仍存在 embedding 非确定性，可能是不同代码路径未覆盖 |
| **修改内容** | "Fix embedding layer non-determinism again" |
| **对精度对齐体系的启发** | **非确定性修复需要全路径覆盖**。一个模块可能有多个调用路径，修复一个路径不够 |

### Timeline 3: 测试确定性化 + 5 位四舍五入

| 字段 | 内容 |
|------|------|
| **时间** | 2023-10-18 前 |
| **Commit** | `5e56a70e8` / `372686445` |
| **问题背景** | Golden values 比较因浮点精度导致误报 |
| **修改内容** | 将 TensorBoard 提取的标量值四舍五入到 5 位小数 |
| **对精度对齐体系的启发** | **Golden values 需要显式精度截断**。不截断则 TB 写入的微小差异会导致 CI 频繁失败 |

### Timeline 4: 确定性模式正式引入

| 字段 | 内容 |
|------|------|
| **时间** | 2024-05-04 |
| **Commit** | `ac08742c9` |
| **作者** | Jared Casper (jcasper@nvidia.com) |
| **涉及文件** | `arguments.py`, `model_parallel_config.py`, `transformer_engine.py`, `training.py`, CI YAML, golden values JSON |
| **问题背景** | 此前确定性相关设置散布在多处，缺乏统一开关 |
| **修改内容** | 新增 `--deterministic-mode` 标志，统一启用 `torch.use_deterministic_algorithms(True)`、禁止 Flash Attention、禁止 fused cross-entropy、要求 NCCL_ALGO 白名单、检查 TE `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` |
| **新增测试** | 更新 golden values JSON 以反映确定性模式的数值差异 |
| **影响范围** | 全框架 |
| **对精度对齐体系的启发** | **确定性必须是一等公民配置项**。散布的 env var 和标志应聚合为单一开关 |

### Timeline 5: MoE 确定性修复

| 字段 | 内容 |
|------|------|
| **时间** | 2024-07-27 |
| **Commit** | `f93a01650` |
| **涉及文件** | `moe_utils.py`, `token_dispatcher.py` |
| **问题背景** | `torch.histc` 在 CUDA 上非确定性 |
| **修改内容** | 替换为 `torch.bincount`（确定性） |
| **对精度对齐体系的启发** | **逐算子审计非确定性**。即使是辅助统计操作（histogram）也可能引入非确定性 |

### Timeline 6: Rerun 状态机引入

| 字段 | 内容 |
|------|------|
| **时间** | 2024-12-08 |
| **Commit** | `cf8435617` |
| **作者** | Cyril Meurillon, Deepak Narayanan |
| **涉及文件** | `rerun_state_machine.py`（新增 1132 行）, `param_and_grad_buffer.py`, `arguments.py`, `checkpointing.py`, `training.py`, `pretrain_gpt.py` |
| **问题背景** | 大规模训练中硬件瞬态故障（bit flip、ECC 错误）导致 NaN/loss spike，难以区分硬件问题和软件 bug |
| **修改内容** | 引入 6 状态 FSM：检测异常 → 原地重放 → checkpoint 重放 → GPU 重分配 → 归因为瞬态/持久/应用 bug |
| **新增测试** | 9 个功能测试用例（disable, enable, transient, persistent_1, persistent_2, reshard, resume, resume_check_grads） |
| **对精度对齐体系的启发** | **硬件故障归因是生产训练的必备能力**。不仅要检测异常，还要自动区分原因 |

### Timeline 7: FP32 Reduce-Scatter 累积

| 字段 | 内容 |
|------|------|
| **时间** | 2025-10-30 |
| **Commit** | `bb216765d` |
| **作者** | Deepak Narayanan |
| **涉及文件** | `reduce_scatter_with_fp32_accumulation.py`（新增 92 行）, `param_and_grad_buffer.py`, `distributed_data_parallel_config.py`, `arguments.py`, 测试 |
| **问题背景** | BF16 梯度 reduce-scatter 在大规模 DP 时累积舍入误差 |
| **修改内容** | all-to-all 收集 BF16 分片后本地 FP32 求和（`torch.sum(..., dtype=torch.float32)`），再 downcast |
| **新增测试** | `test_reduce_scatter_with_fp32_accumulation.py`（78 行）— 20 次随机试验对比 FP32 累积 vs native reduce-scatter |
| **对精度对齐体系的启发** | **通信算子精度是隐蔽 bug 源**。梯度归约的精度需要与模型精度配置独立控制 |

### Timeline 8: 梯度对比测试（Theorem 5.3）

| 字段 | 内容 |
|------|------|
| **时间** | 2025-09-18 |
| **Commit** | `74bec5bed` |
| **作者** | John St John (jstjohn@nvidia.com) |
| **涉及文件** | `test_optimizer_grads_match.py`（新增 342 行）, `run_ci_test.sh`, `model_config.yaml`（checkpoint-consistency 模式）, `README.md`, `gpt-grads.yaml` |
| **问题背景** | 需要理论驱动的方法验证不同并行配置下梯度的数值等价性 |
| **修改内容** | 实现 arxiv:2506.09280 Theorem 5.3 的容差公式 `k × C^(L+1-l) × ε_mach`，支持 TP unsharding、Adam beta=0 trick 暴露原始梯度、6 种并行配置交叉对比 |
| **新增测试** | `gpt3_mcore_reruns_resume_check_grads` 功能测试 + `gpt-grads.yaml` recipe |
| **对精度对齐体系的启发** | **理论驱动的容差设计**优于经验阈值。Theorem 5.3 提供了按层深度和 dtype 自动调整容差的能力 |

### Timeline 9: Activation Logging 引入

| 字段 | 内容 |
|------|------|
| **时间** | 2026-04-18 |
| **Commit** | `8be1e79d1` |
| **涉及文件** | `activation_logging.py`（新增 260 行）, `training_config.py`, `training.py`, `test_activation_logging.py`（100 行） |
| **问题背景** | 需要系统化的前向激活采集能力，支持离线精度分析 |
| **修改内容** | 引入 `ActivationLogger` 类 + TPE（tokens-per-expert）JSONL 日志 + 训练循环集成 |
| **新增测试** | 100 行单元测试覆盖 hook 注册/移除、regex 解析、JSONL 追加 |
| **对精度对齐体系的启发** | **Hook 系统需要模块化设计**。`_register_hooks()` 接受 `module_types` + `hook_factory` + `name_filter`，支持扩展 |

### Timeline 10: Dgrad Logging 引入

| 字段 | 内容 |
|------|------|
| **时间** | 2026-01-24 |
| **Commit** | `dbde759da` |
| **作者** | Deepak Narayanan |
| **涉及文件** | `dgrad_logging.py`（新增 123 行）, `checkpointing.py`（新增 `save_grads()`）, `param_and_grad_buffer.py`, `schedules.py`, `arguments.py` |
| **问题背景** | 需要反向梯度和权重梯度的 dump 能力 |
| **修改内容** | 新增 `DataGradLogger`（backward hook）+ `save_grads()` 通用持久化 + `save_wgrads_interval` / `save_dgrads_interval` 配置 |
| **对精度对齐体系的启发** | **backward hook 是梯度调试的基础**。`register_full_backward_hook` 比 `register_backward_hook` 更可靠（后者已弃用） |

---

## 5. 典型精度问题案例复盘

### Case 1: Embedding 层非确定性（2023-06 → 2023-09 两次修复）

- **现象**: 相同 seed 的多次运行产生不同 loss
- **根因**: `F.embedding()` 的 backward 使用 `scatter_add_`，CUDA 上非确定性
- **定位**: `torch.use_deterministic_algorithms(True)` 后报错定位到 embedding
- **修复**: `28802670f` 用直接索引 `self.weight[masked_input]` 替代。二次修复 `bbc6dc11e` 覆盖遗漏路径
- **新增测试**: 无独立测试，通过 golden values DeterministicTest 间接覆盖
- **借鉴**: 每个使用 `scatter_add_` / `index_add_` / `gather` 的模块都需逐一审计

### Case 2: MoE 路由非确定性（2024-07）

- **现象**: MoE 模型在 `--deterministic-mode` 下仍非确定
- **根因**: `torch.histc` 在 CUDA 上非确定性
- **修复**: `f93a01650` 替换为 `torch.bincount`
- **借鉴**: 辅助操作（非主计算路径的统计算子）也是非确定性源头

### Case 3: Checkpoint Resume 后 Loss 不一致

- **现象**: 从 checkpoint 恢复后 loss 与连续运行不同
- **根因**: 多种可能 — RNG 状态未正确恢复、data iterator 位置不一致、grad scaler 状态丢失
- **修复**: `be8534a19`（2024-12）修复 rerun state machine 的 checkpoint、`5f691d924` 新增 106 个 ckpt-resume 功能测试
- **新增测试**: 106 个 `ckpt-resume` 测试，用 `DeterministicTest` 精确对比
- **借鉴**: Checkpoint 必须保存 **全部** 状态：模型、优化器、RNG、data iterator、grad scaler、rerun FSM

### Case 4: BF16 Reduce-Scatter 精度降级（2025-10）

- **现象**: 大规模 DP 下 BF16 梯度累积误差增长
- **根因**: NCCL reduce-scatter 在 BF16 精度下累积，跨多节点舍入误差叠加
- **修复**: `bb216765d` — all-to-all 收集后 FP32 本地累积
- **新增测试**: `test_reduce_scatter_with_fp32_accumulation.py` 20 次随机对比
- **借鉴**: **通信精度需独立于模型精度控制**

### Case 5: RerunStateMachine NaN 后 Crash（2026-04）

- **现象**: 瞬态 NaN 后 rerun state machine 尝试保存 checkpoint 时 crash (`TypeError: 'NoneType'`)
- **根因**: NaN 检测后立即触发 checkpoint save，但某些状态尚未初始化
- **修复**: `0b5e3ae5f` — 瞬态 NaN/Inf 后不保存 checkpoint
- **借鉴**: **故障恢复代码本身也需要鲁棒性测试**

### Case 6: Precision-Aware Optimizer 零梯度范数（2025 前）

- **现象**: 启用 `use_precision_aware_optimizer` 后 `grad_norm` 返回 0
- **根因**: `use_decoupled_grad` 标志设置错误
- **修复**: `a82fa72d5` — 修正标志设置
- **借鉴**: 混合精度优化器的梯度路由需要端到端验证

### Case 7: MoE 路由精度不足导致训练不稳定

- **现象**: DeepSeek 等细粒度 MoE 训练中路由概率不稳定
- **根因**: 路由计算在 BF16 下精度不足
- **修复**: `dab772382` — 提升路由精度到 FP32/FP64
- **借鉴**: **精度敏感操作需要逐操作审计**，路由虽是辅助计算但直接影响训练稳定性

### Case 8: FSDP Reduce-Scatter 死锁（2024 前）

- **现象**: Megatron-FSDP 训练随机挂起
- **根因**: 非确定性 reduce-scatter 操作顺序导致进程间死锁
- **修复**: `aa4ec9920` — "Fix hang caused by non-deterministic reduce-scatter"
- **借鉴**: 通信非确定性不仅影响精度，还可能导致**死锁**

### Case 9: MTP 零 Token 导致 NaN Loss

- **现象**: 使用 MTP（Multi-Token Prediction）时偶发 NaN loss
- **根因**: 某些 micro-batch 中 MTP 目标 token 数为零，导致除零
- **修复**: `d7500d4d2` — "Fix nan loss caused by zero token in MTP"
- **借鉴**: **NaN 根因不总是精度问题**，也可能是数据/逻辑边界条件

### Case 10: NumPy Overflow（2026-01 前）

- **现象**: 数值累积中 NumPy 整数溢出
- **根因**: 使用 `torch.int32` 累积 grad_num_zero，大模型下溢出
- **修复**: `a01a6c5fe` — 改用 `torch.int64`
- **借鉴**: 即使辅助计数器也需要考虑溢出

---

## 6. 三阶段精度对齐流程映射

### 阶段一：训练前准备与基础对齐

| 检查项 | Megatron 覆盖情况 | 证据 |
|--------|------------------|------|
| 配置一致性 | **部分** | `config_logger.py` dump 但无自动 diff |
| 环境一致性 | **完整** | `NVTE_ALLOW_NONDETERMINISTIC_ALGO`, `CUBLAS_WORKSPACE_CONFIG`, `NCCL_ALGO` |
| seed/RNG | **完整** | 三套 CUDA tracker + checkpoint + per-rank 派生 |
| 数据顺序 | **完整** | `GPTDataset` NumPy RandomState + 确定性 sampler |
| 模型结构 | **完整** | `ModuleSpec` 声明式定义 + `gpt_layer_specs.py` |
| 初始化权重 | **完整** | CPU/GPU 双路径 + 确定性种子 |
| dropout/正则 | **完整** | `CudaRNGStatesTracker` fork/restore |
| deterministic flags | **完整** | `--deterministic-mode` 一键启用 |

**评估**: 阶段一 **完整覆盖**。

### 阶段二：单卡/单步对齐

| 检查项 | Megatron 覆盖情况 | 证据 |
|--------|------------------|------|
| forward loss | **完整** | Golden Values DeterministicTest(rtol=0) |
| activation | **完整** | `ActivationLogger` + `save_grads()` |
| backward gradient | **完整** | `DataGradLogger` + `save_grads()` |
| optimizer update | **完整** | `test_optimizer_grads_match.py` + Theorem 5.3 |
| scheduler | **间接** | Golden Values 追踪 iteration-time |
| loss scaling | **完整** | `DynamicGradScaler` state_dict checkpoint |
| tensor dump | **完整** | 5 种 dump 模式（activations, dgrads, wgrads, params, TPE） |
| operator-level compare | **缺失** | 无独立算子级对比工具 |

**评估**: 阶段二 **大部分覆盖**，缺口是算子级对比。

### 阶段三：多步/分布式/长稳对齐

| 检查项 | Megatron 覆盖情况 | 证据 |
|--------|------------------|------|
| loss curve | **完整** | 900+ golden values × 3 硬件 |
| checkpoint resume | **完整** | 106 个 ckpt-resume 测试 |
| DP/TP/PP/SP/EP correctness | **大部分** | TP 梯度对比有理论证明；PP/SP/EP 通过 golden values 间接覆盖 |
| gradient accumulation | **完整** | micro-batch 累积 + `grad_reduce_in_fp32` |
| communication collectives | **完整** | FP32 reduce-scatter + NCCL_ALGO 控制 |
| mixed precision stability | **完整** | 动态 loss scaling + found_inf 检测 |
| NaN/Inf monitoring | **完整** | Rerun FSM + check_for_nan_in_loss_and_grad |
| CI regression | **完整** | 多硬件 × 多频率（nightly/weekly/merge） |

**评估**: 阶段三 **完整覆盖**。

---

## 7. 可复用设计模式

### Pattern 1: Golden Values JSON 机制

- **设计目标**: 将训练指标序列化为版本化 JSON，跨运行/跨版本/跨硬件对比
- **源码位置**: `tests/functional_tests/python_test_utils/common.py:69-280`
- **工作流程**: TB 事件 → `read_tb_logs_as_list()` 提取 + 四舍五入到 5 位 → JSON 序列化 → `pipeline()` per-step `np.isclose` 对比
- **优点**: Pydantic 模型保证结构一致；双测试模型（deterministic + approximate）兼顾精确性和容忍度；1% 步骤失败允许处理罕见环境噪声
- **局限**: 仅 6 个标量指标，无逐层统计；TB 文件排序依赖 mtime（容器环境可能不可靠）
- **迁移**: 替换 TB accumulator 为目标日志后端 reader，`pipeline()` 本身无框架依赖，可直接移植

### Pattern 2: 分布式 RNG Tracker

- **设计目标**: 确保 TP dropout 使用 per-rank 种子，DP 副本共享种子，activation recompute 完美重放
- **源码位置**: `megatron/core/tensor_parallel/random.py:216-634`
- **工作流程**: 三个命名 RNG 状态（DP/TP/EP）→ `fork()` 上下文管理器保存/恢复 → `CheckpointFunction` 保存三元组 RNG 状态用于 backward recompute
- **优点**: 清晰的抽象层；CUDA graph 兼容；C++ 零拷贝 `share_storage` 扩展
- **局限**: 全局单例模式；EP seed 公式假设 `ep_rank < 10`
- **迁移**: 核心 `CudaRNGStatesTracker` ~330 行，`CheckpointFunction` ~280 行，约 4-6 工程日

### Pattern 3: Rerun 状态机

- **设计目标**: 生产训练中自动归因 NaN/loss spike 到瞬态硬件故障 vs 软件 bug
- **源码位置**: `megatron/core/rerun_state_machine.py:171-1426`
- **工作流程**: 检测异常 → 原地重放（相同 GPU）→ checkpoint 重放（可能不同 GPU）→ 分类为 TRANSIENT/PERSISTENT/BUG
- **优点**: 业界独特的生产级故障归因；`REPORT_DETERMINISM_STATS` 模式可独立用于确定性评测
- **局限**: Alpha 级代码，未经大规模验证
- **迁移**: `REPORT_DETERMINISM_STATS` 模式最先移植（~100 行），完整 FSM 约 15 工程日

### Pattern 4: Theorem 5.3 梯度容差

- **设计目标**: 基于浮点理论为跨并行配置的梯度等价提供数学上合理的容差
- **源码位置**: `test_optimizer_grads_match.py:59-141`
- **工作流程**: Adam beta=0 暴露原始梯度 → 加载分布式 checkpoint → TP unsharding → Frobenius 范数相对误差 ≤ `k × C^(L+1-l) × ε_mach`
- **优点**: 理论驱动优于经验阈值；容差随层深度和 dtype 自动调整
- **局限**: hard-coded row-parallel 层名；word embedding 被 FIXME 跳过；`l=0` 固定为最宽松层
- **迁移**: 核心数学 ~30 行，checkpoint reader ~50 行，约 3 工程日

### Pattern 5: Batch-Invariant Triton 内核

- **设计目标**: 确保相同输入在不同 batch 分割下产出 bit-identical 前向输出
- **源码位置**: `megatron/core/transformer/custom_layers/batch_invariant_kernels.py`
- **工作流程**: 替换 `aten::mm`, `aten::addmm`, `aten::_log_softmax`, `aten::mean.dim` + TE GEMM/RMSNorm → 固定 block size Triton persistent kernel
- **优点**: 直接验证梯度累积不依赖 micro-batch 排序
- **局限**: 仅覆盖前向；不支持 FP8；显著性能开销
- **迁移**: 需要 Triton ≥ 2.0，约 5 工程日

---

## 8. 缺口分析与改造建议

### P0: 必须补齐

#### 8.1 自动化精度回归二分工具

- **问题**: 现有 `tools/bisect.sh` 存在 typo bug（`${that sGOLDEN_DIR}`）、hard-coded 测试用例、无自动 GOOD/BAD 退出码
- **为什么重要**: 精度回归定位目前需要人工二分 + 多次 GPU 运行，耗时数天
- **当前部分实现**: `bisect.sh` 和 `bisect.md` 存在但不可用
- **建议设计**: `tools/bisect_runner.py` — 接受 `--good <sha>`, `--bad <sha>`, `--test-case <name>`，在 `--good` 生成 golden values，然后 `git bisect run` 自动跑
- **预期收益**: 回归定位从天级降到小时级

#### 8.2 单命令 "dump step N 全部张量"

- **问题**: dump 需要修改代码或添加配置，无 CLI 一键入口
- **为什么重要**: 精度调试的第一步就是获取逐层张量快照
- **当前部分实现**: `save_activations_interval` 等配置字段存在但未暴露为 CLI 参数
- **建议设计**: `--tensor-dump-step N --tensor-dump-dir /path` CLI 参数，在指定 step 自动启用所有 dump
- **预期收益**: 张量级调试从"改代码 + 重跑"变为"加参数 + 跑"

#### 8.3 跨 TP-size Loss 等价测试

- **问题**: 仅有 1 个测试用例（`gpt3_mcore_reruns_resume_check_grads`）覆盖跨 TP 梯度对比，且仅 1 step
- **为什么重要**: 并行策略变更是最常见的精度回归源
- **当前部分实现**: Theorem 5.3 框架存在，但覆盖不足
- **建议设计**: pytest 参数化测试 — 8 层 hidden=128 小模型，TP=1 vs TP=2，50 步，`DeterministicTest` 对比 loss
- **预期收益**: 每个 PR 自动验证 TP 正确性，< 60 秒

#### 8.4 算子级对比框架

- **问题**: 无独立工具逐算子（matmul, softmax, layernorm）对比两次运行的输出
- **为什么重要**: 当逐层对比发现差异后，需要进一步定位到具体算子
- **建议设计**: 扩展 `LINEAR_TYPES` 包含 Softmax/LayerNorm，添加 `tools/compare_activations.py` 加载两组 `.pth` dump 逐键对比
- **预期收益**: 精度发散定位从小时级降到分钟级

### P1: 强烈建议补齐

#### 8.5 Loss 曲线可视化对比工具

- **问题**: 无可视化工具对比两组 golden values 或 TensorBoard 日志
- **建议**: `tools/compare_loss_curves.py` 用 plotly 生成 HTML 报告

#### 8.6 逐层梯度范数追踪

- **问题**: 仅有全局 `params-norm`，无逐层梯度范数
- **建议**: `--log-layer-grad-norms` 标志，在 `finalize_model_grads()` 后逐层计算 Frobenius 范数

#### 8.7 自动 "首次发散点" 检测器

- **问题**: 定位两次运行的首个发散层/步骤需人工加载 dump 对比
- **建议**: `tools/find_divergence.py` 加载两组 activation dump 目录，逐步逐层报告首个超阈值点

#### 8.8 跨硬件对齐容差表征

- **问题**: A100/H100/GB200 各有独立 golden values，从不交叉对比
- **建议**: weekly CI 加载两个硬件的 golden values，用 `ApproximateTest(rtol=0.001)` 对比

### P2: 长期优化

#### 8.9 模块间数值契约规范

- **问题**: 仅 Theorem 5.3 一个形式化数值契约
- **建议**: `@numerical_contract` 装饰器 + 标准化压力测试

#### 8.10 精度预算系统

- **问题**: 无累积浮点误差跟踪
- **建议**: FP64 影子计算 + 逐层误差累积 vs 理论上界对比

---

## 9. 推荐学习路线

### 第 1 步：读文档

1. `skills/update-golden-values/SKILL.md` — Golden Values 更新工作流
2. `tests/functional_tests/test_cases/gpt/gpt3_mcore_reruns_resume_check_grads/README.md` — 梯度对比方法论
3. `tools/bisect.md` — 二分定位方法（虽有 bug，理念有价值）

### 第 2 步：跑 examples/tests

1. 单卡：`torchrun --nproc_per_node 1 pretrain_gpt.py --deterministic-mode --save-activations-interval 1 ...`
2. Golden Values 对比：`python tests/functional_tests/python_test_utils/get_test_results_from_tensorboard_logs.py --logs-dir <tb_logs> --output-path golden.json`
3. 运行 `pytest tests/unit_tests/transformer/test_te_layers_batch_invariant.py -v` 理解 batch-invariant 测试

### 第 3 步：读源码（按优先级）

| 顺序 | 文件 | 理解目标 |
|------|------|----------|
| 1 | `tests/functional_tests/python_test_utils/common.py` | Golden Values 核心框架 |
| 2 | `megatron/core/tensor_parallel/random.py` | 分布式 RNG 追踪器 |
| 3 | `megatron/training/activation_logging.py` + `dgrad_logging.py` | 张量 dump hook 体系 |
| 4 | `tests/functional_tests/python_test_utils/test_optimizer_grads_match.py` | Theorem 5.3 梯度对比 |
| 5 | `megatron/core/rerun_state_machine.py` | 故障归因 FSM |
| 6 | `megatron/core/optimizer/grad_scaler.py` | 动态 loss scaling |
| 7 | `megatron/core/distributed/reduce_scatter_with_fp32_accumulation.py` | 通信精度控制 |
| 8 | `megatron/core/transformer/custom_layers/batch_invariant_kernels.py` | Batch-invariant 内核 |
| 9 | `megatron/training/arguments.py:1529-1537` | 确定性模式入口 |
| 10 | `megatron/core/distributed/finalize_model_grads.py` | 梯度同步全流程 |

### 第 4 步：复现关键 commits

1. `28802670f` — 复现 embedding 非确定性问题，理解 `scatter_add_` 的影响
2. `ac08742c9` — 理解 `--deterministic-mode` 的完整效果链
3. `74bec5bed` — 跑 `checkpoint-consistency` 测试，理解 Theorem 5.3 容差
4. `bb216765d` — 对比 FP32 累积 vs native reduce-scatter 的数值差异

### 第 5 步：抽象设计模式

1. Golden Values Pattern → 提炼为独立 Python 包
2. RNG Tracker Pattern → 实现 `CudaRNGStatesTracker` 等价
3. Theorem 5.3 容差框架 → 应用于自研并行策略验证
4. Activation/Gradient Hook System → 实现模块化 hook 注册表

### 第 6 步：迁移到自研训练系统

| 优先级 | 迁移项 | 工程日 |
|--------|--------|--------|
| P0 | Golden Values 对比框架 | 2 天 |
| P0 | RNG Tracker | 4-6 天 |
| P0 | Theorem 5.3 梯度对比 | 3 天 |
| P1 | Activation/Gradient Dump | 2 天 |
| P1 | Checkpoint Round-Trip 测试 | 3 天 |
| P1 | 动态 Loss Scaling | 2 天 |
| P1 | FP32 Reduce-Scatter | 1 天 |
| P2 | Rerun State Machine | 15 天 |
| P2 | Batch-Invariant 内核 | 5 天 |
| P2 | Config Logger | 1 天 |

---

## 10. 对自研分布式训练系统的迁移建议

### 10.1 第一周：建立基础

1. 实现 Golden Values JSON 读写 + `pipeline()` 对比函数
2. 实现三套 CUDA RNG tracker（DP/TP/EP），with fork/restore
3. 运行首个单卡 golden values 回归测试

### 10.2 第二周：张量级调试

4. 实现 `ActivationLogger` + `DataGradLogger` hook 系统
5. 实现 `save_grads()` per-rank 持久化
6. 添加 `--tensor-dump-step` CLI 参数

### 10.3 第三周：分布式正确性

7. 实现 Theorem 5.3 跨 TP 梯度对比
8. 添加 checkpoint-resume DeterministicTest
9. 实现 FP32 reduce-scatter 累积

### 10.4 第四周及后续

10. 将全部测试接入 CI（nightly golden values regression）
11. 实现 Rerun State Machine 的 `REPORT_DETERMINISM_STATS` 模式
12. 逐步扩展并行策略矩阵覆盖

---

## Appendix A. 检索关键词与命令记录

### 源码搜索（实际执行）

```bash
# Determinism
git grep -c "deterministic\|determinism\|reproducib"   # 315 hits
git grep -c "seed\|random\|rng"                         # 1033 hits
git grep -c "allow_tf32\|cudnn.benchmark\|CUBLAS_WORKSPACE" # 25 hits

# Golden/Regression
git grep -c "golden\|baseline\|regression"              # 653 hits

# Tensor Dump
git grep -c "dump\|save_activation\|save_gradient"      # 127 hits

# Numerical Comparison
git grep -c "allclose\|assert_close\|rtol\|atol\|tolerance" # 922 hits

# NaN/Overflow
git grep -c "nan\|inf\|overflow\|loss_scale\|grad_scaler" # 441 hits

# Mixed Precision
git grep -c "fp32\|fp16\|bf16\|fp8\|bfloat16\|float16" # 2158 hits

# Distributed
git grep -c "all_reduce\|reduce_scatter\|all_gather\|collective" # 1125 hits

# Checkpoint
git grep -c "checkpoint.*resume\|save_checkpoint\|load_checkpoint" # 278 hits

# CI/Tests
find tests/ -name "*.py" | wc -l                        # 370+ test files
find tests/functional_tests/test_cases -name "golden_values*.json" | wc -l # 900+ files
```

### Git History 搜索（实际执行）

```bash
git log --oneline --all --grep="determin"               # 22 commits
git log --oneline --all --grep="golden"                  # 40+ commits
git log --oneline --all --grep="precision"               # 18 commits
git log --oneline --all --grep="rerun"                   # 10 commits
git log --oneline --all --grep="gradient.*match\|check.*grad" # 10 commits
git log --oneline --all --grep="activation.*log\|dgrad.*log" # 3 commits
git log --oneline --all --grep="loss.*scale\|overflow\|nan\|NaN" # 30 commits
git log --oneline --all --grep="reduce_scatter\|all_reduce\|fp32.*accum" # 9 commits
git log --oneline --all --grep="checkpoint.*resume"      # 18 commits
git log --follow -- megatron/core/rerun_state_machine.py # 18 commits
git log --follow -- tests/functional_tests/python_test_utils/test_optimizer_grads_match.py # 1 commit
```

---

## Appendix B. 关键文件清单

| 类别 | 文件路径 | 行数 | 核心功能 |
|------|----------|------|----------|
| Golden Values 核心 | `tests/functional_tests/python_test_utils/common.py` | ~280 | 数据模型 + 对比管线 |
| Golden 生成 | `tests/functional_tests/python_test_utils/get_test_results_from_tensorboard_logs.py` | ~82 | TB → JSON |
| 统计容差 | `tests/functional_tests/python_test_utils/compute_golden_statistics.py` | ~500 | 多运行统计 + 容差推荐 |
| KL 对比 | `tests/test_utils/python_scripts/compare_golden_values_kl.py` | ~100 | 新旧 golden diff |
| 梯度对比 | `tests/functional_tests/python_test_utils/test_optimizer_grads_match.py` | 343 | Theorem 5.3 |
| RNG Tracker | `megatron/core/tensor_parallel/random.py` | ~634 | 分布式 RNG |
| Rerun FSM | `megatron/core/rerun_state_machine.py` | 1426 | 故障归因 |
| Activation Dump | `megatron/training/activation_logging.py` | ~260 | 前向 hook |
| Gradient Dump | `megatron/training/dgrad_logging.py` | ~123 | 反向 hook |
| Grad Scaler | `megatron/core/optimizer/grad_scaler.py` | ~165 | 动态 loss scaling |
| FP32 ReduceScatter | `megatron/core/distributed/reduce_scatter_with_fp32_accumulation.py` | 92 | 通信精度 |
| Batch-Invariant | `megatron/core/transformer/custom_layers/batch_invariant_kernels.py` | 1020 | Triton 内核 |
| 确定性模式 | `megatron/training/arguments.py:1529-1537` | ~10 | 统一开关 |
| SSM 确定性 | `megatron/core/ssm/ops/determinism.py` | ~130 | Mamba 确定性 |
| Config Logger | `megatron/core/config_logger.py` | ~127 | 配置快照 |
| 训练循环 | `megatron/training/training.py` | ~3300 | train_step() |
| Checkpoint | `megatron/training/checkpointing.py` | ~1200 | save/load + save_grads |
| TP Layers | `megatron/core/tensor_parallel/layers.py` | ~900 | 并行线性层 |
| 梯度同步 | `megatron/core/distributed/finalize_model_grads.py` | ~600 | 全流程梯度归约 |

---

## Appendix C. 关键 Commits / PR / Issues 清单

| Commit | 日期 | 主题 | 文件变更 | 重要性 |
|--------|------|------|----------|--------|
| `28802670f` | 2023-06-08 | 首个非确定性修复（embedding） | 3 files | ★★★★ |
| `bbc6dc11e` | 2023-09-29 | Embedding 非确定性二次修复 | 1 file | ★★★ |
| `5e56a70e8` | 2023-10 | 测试确定性化 + 5 位四舍五入 | — | ★★★ |
| `ac08742c9` | 2024-05-04 | `--deterministic-mode` 引入 | 14 files | ★★★★★ |
| `f93a01650` | 2024-07-27 | MoE histc→bincount 确定性修复 | 2 files | ★★★ |
| `cf8435617` | 2024-12-08 | Rerun State Machine 初始引入 | 10 files, +1132 行 | ★★★★★ |
| `be8534a19` | 2024-12-13 | Rerun FSM checkpoint 修复 | — | ★★★ |
| `74bec5bed` | 2025-09-18 | Gradient Comparison Test (Theorem 5.3) | 6 files, +675 行 | ★★★★★ |
| `bb216765d` | 2025-10-30 | FP32 Reduce-Scatter 累积 | 6 files, +200 行 | ★★★★ |
| `dabfbc4c6` | — | 集群特定 golden values 引入 | — | ★★★★ |
| `dbde759da` | 2026-01-24 | Dgrad Logging 引入 | 7 files, +123 行 | ★★★★ |
| `8be1e79d1` | 2026-04-18 | Activation Logging 引入 | 6 files, +419 行 | ★★★★ |
| `0b5e3ae5f` | 2026-04-07 | Rerun FSM NaN 后 crash 修复 | — | ★★★ |
| `4e85d74ae` | 2026 | 修正 deterministic/approximate 测试阈值 | — | ★★★ |
| `aa4ec9920` | — | FSDP reduce-scatter 死锁修复 | — | ★★★ |
| `dab772382` | — | MoE 路由精度提升到 FP32/FP64 | — | ★★★★ |
| `d7500d4d2` | — | MTP 零 token NaN fix | — | ★★★ |
| `a01a6c5fe` | — | grad_num_zero int64 溢出修复 | — | ★★ |

---

### 代码质量问题清单（审查中发现）

| 文件 | 行号 | 问题 | 严重性 |
|------|------|------|--------|
| `common.py` | 162-170 | double-open bug — 文件打开在 `os.path.exists()` 检查之前 | 中 |
| `tools/bisect.sh` | 69 | typo `${that sGOLDEN_DIR}` — 变量名含空格 | 高 |
| `test_optimizer_grads_match.py` | 224-228 | `FIXME: Skipping` word embedding/output layer — 最大参数未对比 | 高 |
| `test_pretraining_resume_checkpoint_pipeline.py` | 47 | 过时注释描述未实现的 NaN 替换行为 | 低 |
| `config_logger.py` | 93 | `bare except` 静默将不可序列化类型转为字符串 | 中 |
| `rerun_state_machine.py` | 1258-1263 | `__getstate_`/`__setstate` 缺少尾部下划线 — pickle 自定义方法永远不会被调用 | 高 |
