# KernelWiki Training Library Analysis: Megatron-LM

**Framework**: NVIDIA/Megatron-LM
**Local Path**: `/root/Megatron-LM`
**Analysis Date**: 2026-05-28
**Library Type**: **Full-Stack Training Framework** (all six dimensions analyzed equally)

---

## Dimension 1: Compute Kernels

### Kernel File Census
Total kernel files: **28**
- CUDA/C++: **2 files**
  - `megatron/core/resharding/nvshmem_copy_service/kernels/chunked_kernel.cu` (1 kernel)
  - `megatron/core/nccl_allocator.py` (inline C++ via `load_inline`, allocator not a compute kernel)
  - `megatron/core/datasets/helpers.cpp` (CPU-only Pybind11 extension -- not a GPU kernel)
- Triton: **26 files** across 5 directories, containing **82 `@triton.jit` kernel functions**
  - `megatron/core/fusions/` (4 files, 13 kernels)
  - `megatron/core/inference/` (13 files, 51 kernels)
  - `megatron/core/ssm/ops/` (6 files, 13 kernels)
  - `megatron/core/transformer/custom_layers/` (1 file, 4 kernels)
  - `megatron/core/transformer/moe/` (1 file, 2 kernels)
- Extension entry points: **1** (`nccl_allocator.py` via `torch.utils.cpp_extension.load_inline`)
- JIT-fused PyTorch functions: **11+** via `@jit_fuser` (resolves to `torch.compile` or `torch.jit.script`) in `fused_bias_gelu.py`, `fused_bias_geglu.py`, `fused_bias_swiglu.py`, `fused_bias_dropout.py`, `fused_cross_entropy.py`, `fused_weighted_squared_relu.py`, `fused_pad_routing_map.py`, `activations.py`

**Key architectural finding**: Megatron-LM is primarily a **kernel orchestrator**, not a kernel library. The vast majority of heavy-compute GPU kernels (GEMM, attention, normalization, optimizer step) come from upstream libraries. The 82 native Triton kernels split: ~51 inference-only (62%), ~13 SSM forward-only (16%), ~13 in `fusions/` for training, ~5 in `transformer/` for batch-invariant and MoE stashing.

### Training-Specific Kernels

| Kernel | File Path | Proposed Tag | Description |
|--------|-----------|--------------|-------------|
| `bias_gelu_back`, `GeLUFunction.backward` | `megatron/core/fusions/fused_bias_gelu.py:L26,L44` | `activation-backward` | JIT-fused backward for bias+GeLU; computes dGeLU gradient using tanh approximation |
| `bias_geglu_back`, `quick_geglu_back`, `weighted_quick_geglu_back`, `weighted_bias_quick_geglu_back` + 4 autograd `.backward()` | `megatron/core/fusions/fused_bias_geglu.py:L69,L221,L240,L279` | `activation-backward` | JIT-fused backward for bias+GeGLU and weighted quick-GeGLU variants |
| `swiglu_back`, `bias_swiglu_back`, `weighted_swiglu_back` + 3 autograd `.backward()` | `megatron/core/fusions/fused_bias_swiglu.py:L55,L73,L90` | `activation-backward` | JIT-fused backward for SwiGLU activation family with FP8 storage support |
| `weighted_squared_relu_back`, `WeightedSquaredReLUFunction.backward` | `megatron/core/fusions/fused_weighted_squared_relu.py:L41,L79` | `activation-backward` | JIT-fused backward for weighted squared ReLU with weight gradient |
| `calculate_gradients`, `_VocabParallelCrossEntropy.backward` | `megatron/core/fusions/fused_cross_entropy.py:L64,L124` | `loss-backward` | JIT-fused cross-entropy gradient with tensor-parallel AllReduce fusion |
| `ScaledUpperTriangMaskedSoftmax.backward` | `megatron/core/fusions/fused_softmax.py:L40-56` | `softmax-backward` | Calls `scaled_upper_triang_masked_softmax_cuda.backward` (provided by apex) |
| `ScaledMaskedSoftmax.backward` | `megatron/core/fusions/fused_softmax.py:L90-105` | `softmax-backward` | Calls `scaled_masked_softmax_cuda.backward` (provided by apex) |
| `ScaledSoftmax.backward` | `megatron/core/fusions/fused_softmax.py:L136-151` | `softmax-backward` | Calls `scaled_softmax_cuda.backward` (provided by apex) |
| `rotary_bwd_q_kernel` | `megatron/core/fusions/fused_mla_yarn_rope_apply.py:L148` | `rope-backward` | Triton backward for YARN RoPE applied to MLA query |
| `rotary_bwd_kv_kernel` | `megatron/core/fusions/fused_mla_yarn_rope_apply.py:L487` | `rope-backward` | Triton backward for YARN RoPE applied to MLA key-value |
| `_multihot_to_indices_kernel` | `megatron/core/fusions/fused_indices_converter.py:L111` | `moe-routing-backward` | Triton backward: converts multihot gradient back to topk indices format |
| `bias_dropout_add_fused_train` | `megatron/core/fusions/fused_bias_dropout.py:L70` | `fused-residual` | JIT-fused bias+dropout+residual add (training path with dropout enabled) |
| `BatchInvariantTEGemmFn.backward` | `megatron/core/transformer/custom_layers/batch_invariant_kernels.py:L775` | `persistent-gemm` | Backward for batch-invariant GEMM using Triton persistent matmul |
| `BatchInvariantRMSNormFn.backward` | `megatron/core/transformer/custom_layers/batch_invariant_kernels.py:L912` | `rmsnorm-backward` | Backward for batch-invariant RMSNorm Triton kernel |
| `_paged_stash_copy_kernel` | `megatron/core/transformer/moe/paged_stash.py:L130` | `moe-activation-stash` | Triton kernel to stash MoE activations into paged buffer during forward |
| `_paged_stash_pop_kernel` | `megatron/core/transformer/moe/paged_stash.py:L264` | `moe-activation-stash` | Triton kernel to restore stashed MoE activations during backward |

### Inference-Shared Kernels (with training behavior differences)

| Kernel | File Path | Training Behavior Difference |
|--------|-----------|------------------------------|
| `bias_gelu` / `bias_swiglu` / `geglu` etc. (forward) | `megatron/core/fusions/fused_bias_*.py` | Training stores activations for backward via `save_for_backward` with optional FP8 compression and CPU offload |
| `FusedScaleMaskSoftmax.forward_fused_softmax` | `megatron/core/fusions/fused_softmax.py` | Calls apex CUDA kernels. Training saves results for backward; inference is stateless |
| `rotary_fwd_q_kernel`, `rotary_fwd_kv_kernel` | `megatron/core/fusions/fused_mla_yarn_rope_apply.py:L68,L379` | In-place RoPE. Training wraps in autograd Function saving cos/sin |
| `_indices_to_multihot_kernel` | `megatron/core/fusions/fused_indices_converter.py:L31` | Training saves position_map for backward gradient routing |
| `bias_dropout_add_fused_inference` | `megatron/core/fusions/fused_bias_dropout.py:L77` | Inference variant skips dropout (prob=0); uses in-place ops |
| `matmul_kernel_persistent` | `megatron/core/transformer/custom_layers/batch_invariant_kernels.py:L73` | Persistent Triton GEMM used in both modes |
| SSM ops: `_chunk_scan_fwd`, `_chunk_state_fwd`, `_state_passing_fwd`, etc. | `megatron/core/ssm/ops/*.py` | Forward-only Triton. Training backward from external `mamba_ssm` |

### Fused Kernels

| Kernel | Operations Fused | Estimated Memory Savings |
|--------|-----------------|------------------------|
| `bias_gelu` / `bias_gelu_back` | Bias + GeLU (tanh approx) | Eliminates 1 intermediate tensor |
| `bias_geglu` / `geglu` + backward | Bias + split + GeLU gate multiply | Eliminates 2 intermediate tensors |
| `bias_swiglu` / `swiglu` + backward | Bias + split + SiLU gate multiply, optional FP8 store | Eliminates 2 intermediates + 50% via FP8 |
| `_squared_relu_quantize_kernel` | Squared ReLU + MXFP8 quantize + scale swizzle | Eliminates 1 BF16 intermediate; output is FP8 (50%) |
| `bias_dropout_add_fused_train/inference` | Bias + dropout + residual add | Eliminates 2 intermediates |
| `FusedScaleMaskSoftmax` | Scale + mask + softmax (apex CUDA) | Eliminates 1-2 intermediates |
| `_VocabParallelCrossEntropy` | LogSoftmax + cross-entropy + AllReduce batching | Fuses 2 AllReduce calls into 1; avoids full logit materialization |
| `fused_mla_yarn_rope_apply` | In-place RoPE with YARN scaling on MLA Q/KV | Zero extra memory (in-place) |
| `_multimem_reduce_scatter_residual_add_kernel` | RS + residual add + RMSNorm | Eliminates 3 kernel launches + 2 intermediates |
| `_fused_moe_kernel` (vLLM-style) | Token permutation + grouped GEMM + activation | Eliminates separate permutation buffer |
| `_fused_metadata_kernel` | Multicast store + barrier + sum/prefix/max reduce | Replaces 5 separate kernel launches |
| `_permute_quantize_mxfp8_kernel` | Token permutation + MXFP8 quantize + scale swizzle | Eliminates BF16 permuted intermediate |

### Kernel Dependency Graph

| Provider Library | Kernel Types Provided | Import/Include Evidence |
|-----------------|----------------------|------------------------|
| **NVIDIA Apex** | Fused LayerNorm, Scaled Masked Softmax CUDA (3 variants), FusedAdam, FusedSGD, `multi_tensor_applier` | `fused_layer_norm.py:L16-27`, `fused_softmax.py:L31,81,127`, `optimizer/__init__.py:L20-21` |
| **NVIDIA TransformerEngine** | FP8 Linear (GEMM), LayerNorm/RMSNorm, DotProductAttention (FlashAttention backend), FusedAdam/FusedSGD (preferred over apex), FP8 quantization/cast | `extensions/transformer_engine.py:L62-82`, `optimizer/__init__.py:L14-15`, `fp8_utils.py:L364` |
| **Flash Attention** (`flash_attn`) | Memory-efficient attention forward/backward | `megatron/core/utils.py:L364` via TE DotProductAttention backend |
| **FlashInfer** | Fused MoE grouped GEMM, MXFP8 quantize/matmul, fused RoPE, sampling | `transformer/moe/experts.py:L67`, `inference/quantization/utils.py:L17`, `inference/sampling/flashinfer_sampling.py:L9` |
| **mamba_ssm** | SSM combined scan+conv1d (training with backward), RMSNormGated | `ssm/mamba_mixer.py:L60` |
| **causal_conv1d** | Causal conv1d with CUDA backward (training) | `ssm/mamba_mixer.py:L52` |
| **CuPy** | Runtime CUDA kernel compilation (NVRTC) for resharding | `resharding/nvshmem_copy_service/core/kernel_launcher.py:L13` |
| **PyTorch** (`torch.compile`/`torch.jit.script`) | JIT-fused element-wise kernels for activations, dropout, cross-entropy | `megatron/core/jit.py:L7,21` |

### Proposed New kernel_types

| Tag | Representative File | Description |
|-----|---------------------|-------------|
| `activation-backward` | `megatron/core/fusions/fused_bias_swiglu.py` | Backward kernels for fused activation functions (SwiGLU, GeGLU, GeLU, squared ReLU) |
| `loss-backward` | `megatron/core/fusions/fused_cross_entropy.py` | Cross-entropy gradient with tensor-parallel AllReduce fusion |
| `softmax-backward` | `megatron/core/fusions/fused_softmax.py` | Apex CUDA softmax backward kernels (3 variants) |
| `rope-backward` | `megatron/core/fusions/fused_mla_yarn_rope_apply.py` | Triton backward kernels for MLA YARN RoPE |
| `moe-routing-backward` | `megatron/core/fusions/fused_indices_converter.py` | Triton backward for MoE routing index format conversion |
| `persistent-gemm` | `megatron/core/transformer/custom_layers/batch_invariant_kernels.py` | Triton persistent matmul for batch-invariant workloads |
| `rmsnorm-backward` | `megatron/core/transformer/custom_layers/batch_invariant_kernels.py` | Backward for batch-invariant Triton RMSNorm |
| `moe-activation-stash` | `megatron/core/transformer/moe/paged_stash.py` | Triton kernels for paged MoE activation stashing |
| `fused-residual` | `megatron/core/fusions/fused_bias_dropout.py` | JIT-fused bias+dropout+residual add |
| `ssm-scan` | `megatron/core/ssm/ops/ssd_chunk_scan.py` | Mamba/SSD forward scan Triton kernels |
| `kv-cache-append` | `megatron/core/inference/contexts/fused_kv_append_kernel.py` | Scatter K/V to paged KV cache blocks |
| `moe-fused-gemm` | `megatron/core/inference/moe/vllm_fused_moe.py` | vLLM-style fused MoE grouped GEMM |
| `moe-permute` | `megatron/core/inference/moe/permute.py` | Token permutation/unpermutation for MoE dispatch |
| `mxfp8-quantize` | `megatron/core/inference/quantization/mxfp8_quantize.py` | MXFP8 quantize with cuBLAS-compatible scale swizzle |
| `speculative-verify` | `megatron/core/inference/text_generation_controllers/mtp_utils_triton.py` | Speculative decoding KV-cache rewind and verification |

---

## Dimension 2: Communication Kernels and Strategies

### Collective Operations

| Operation | Algorithm(s) | SM Usage | File Path |
|-----------|-------------|----------|-----------|
| **AllReduce** | NCCL via `torch.distributed.all_reduce`; TE symmetric AR (`two_shot`, `one_shot`, `multimem_all_reduce`) | NCCL-managed; symmetric AR uses Triton multimem (SM >= 9) | `megatron/core/tensor_parallel/mappings.py:31`, `megatron/core/distributed/finalize_model_grads.py:258`, `megatron/core/transformer/transformer_config.py:1021` |
| **ReduceScatter (first dim)** | `torch.distributed.reduce_scatter_tensor` (NCCL ring/tree); FP32-accumulation variant via all-to-all + local FP32 sum | NCCL-managed; FP32-accum variant SM-based local sum | `megatron/core/tensor_parallel/mappings.py:155-194`, `megatron/core/distributed/reduce_scatter_with_fp32_accumulation.py:42-93` |
| **ReduceScatter (last dim)** | Reshape to first-dim RS | Same as first-dim RS | `megatron/core/tensor_parallel/mappings.py:99-111` |
| **AllGather (first dim)** | `torch.distributed.all_gather_into_tensor` (NCCL) | NCCL-managed | `megatron/core/tensor_parallel/mappings.py:114-152` |
| **AllGather (last dim)** | AG into first dim + chunk + concat along last dim | NCCL-managed | `megatron/core/tensor_parallel/mappings.py:80-96` |
| **AllToAll** | `torch.distributed.all_to_all_single` (equal & unequal splits); supports `use_nccl_stream=True` async | NCCL-managed | `megatron/core/tensor_parallel/mappings.py:420-480` |
| **AllToAll sp2hp / hp2sp** | Reshape + AllToAll for sequence-to-hidden and hidden-to-sequence conversions | NCCL-managed | `megatron/core/tensor_parallel/mappings.py:562-617` |
| **P2P Send/Recv** | `torch.distributed.isend/irecv`, `batch_isend_irecv`, optional `ring_exchange` | 0 SM (NCCL async) | `megatron/core/pipeline_parallel/p2p_communication.py:17-52, 55-128` |
| **Multimem AllGather (NVLS)** | Triton kernel: local LD + multicast ST via `multimem.st` + barrier | SM-resident Triton (128 blocks, 32 warps) | `megatron/core/inference/communication/torch_symm_triton/collectives.py:29-92, 230-267` |
| **Multimem ReduceScatter (NVLS)** | Triton kernel: barrier + `multimem.ld_reduce` (bf16x2 or f32) + local ST | SM-resident Triton | `megatron/core/inference/communication/torch_symm_triton/collectives.py:158-368` |
| **Fused 3-tensor AllGather (NVLS)** | Single Triton kernel processing 3 tensors with 1 barrier | SM-resident Triton | `megatron/core/inference/communication/torch_symm_triton/collectives.py:94-156, 270-321` |
| **Fused RS+ResAdd+RMSNorm+AG (NVLS)** | Single Triton kernel: barrier -> multimem.ld_reduce -> residual add -> RMSNorm -> multicast ST -> barrier | SM-resident Triton | `megatron/core/inference/communication/torch_symm_triton/fused_collectives.py:114-280` |
| **Variable-count AllGatherV (NVLS)** | Triton kernel: per-CTA token processing, 128-bit and 64-bit paths, variable tokens per rank | SM-resident Triton | `megatron/core/inference/communication/torch_symm_triton/variable_collectives.py:40-151, 528-628` |
| **Variable-count ReduceScatterV (NVLS)** | Triton kernel: barrier + multimem.ld_reduce per-token with variable offsets | SM-resident Triton | `megatron/core/inference/communication/torch_symm_triton/variable_collectives.py:153-354` |
| **Fused 3-tensor AllGatherV (NVLS)** | Single Triton kernel for 3 tensors with independent hidden_size/dtype, auto 128/64-bit | SM-resident Triton | `megatron/core/inference/communication/torch_symm_triton/variable_collectives.py:357-776` |
| **NVSHMEM batched copy** | CUDA kernel: chunked 128KB copies with float4 vectorization, shared-memory metadata prefetch | 75 blocks x 1024 threads | `megatron/core/resharding/nvshmem_copy_service/kernels/chunked_kernel.cu:30-80` |

### Communication-Compute Overlap Patterns

| Pattern | Mechanism | Evidence |
|---------|-----------|----------|
| **TP comm overlap (AG+GEMM forward)** | TransformerEngine userbuffer: pipelined AG with GEMM splits (`ub_overlap_ag`). Configurable per-layer (`tp_comm_overlap_disable_qkv`, `tp_comm_overlap_disable_fc1`) | `megatron/core/model_parallel_config.py:178-250`, `megatron/core/extensions/transformer_engine.py:811-843` |
| **TP comm overlap (RS+GEMM forward)** | TransformerEngine userbuffer: pipelined RS with GEMM splits (`ub_overlap_rs`) | `megatron/core/model_parallel_config.py:199-231` |
| **TP comm overlap (AG+DGRAD backward)** | Bulk AG overlapped with activation gradient GEMM (`tp_comm_bulk_wgrad`) | `megatron/core/model_parallel_config.py:184-187` |
| **TP comm overlap (RS+WGRAD backward)** | Bulk RS overlapped with weight gradient GEMM; RS+DGRAD variant (`tp_comm_overlap_rs_dgrad`) | `megatron/core/model_parallel_config.py:189-207` |
| **DDP grad overlap** | Async all-reduce/reduce-scatter of gradient buckets overlapped with backward compute. Bucket-based with configurable size (default max(40M, 1M*dp_size)) | `megatron/core/distributed/distributed_data_parallel_config.py:18-19`, `megatron/core/distributed/param_and_grad_buffer.py:241, 624` |
| **DDP param gather overlap** | Async all-gather of params overlapped with forward compute (for distributed optimizer) | `megatron/core/distributed/distributed_data_parallel_config.py:21-22`, `megatron/core/distributed/param_and_grad_buffer.py:351-440` |
| **PP p2p comm overlap** | Non-blocking isend/irecv with async wait handles (`overlap_p2p_comm`, `overlap_p2p_comm_warmup_flush`) | `megatron/core/model_parallel_config.py:298-341`, `megatron/core/pipeline_parallel/p2p_communication.py:598-616` |
| **MoE EP A2A overlap (combined 1F1B)** | Forward of micro-batch N overlapped with backward of micro-batch N-1. EP A2A hidden by attention/MLP compute | `megatron/core/model_parallel_config.py:256-284`, `megatron/core/pipeline_parallel/combined_1f1b.py:24-54` |
| **MoE dispatch backward wgrad deferral** | Expert wgrad deferred to separate CUDA stream, overlapping with EP A2A backward communication | `megatron/core/model_parallel_config.py:264-270` |
| **MoE EP early attention memory release** | Attention backward reordered to execute before MLP forward during EP overlap | `megatron/core/model_parallel_config.py:273-284` |
| **Delay wgrad compute** | Weight gradient computation delayed to improve batch-level communication overlapping | `megatron/core/model_parallel_config.py:261-262`, `megatron/core/distributed/distributed_data_parallel_config.py:182-183` |
| **FSDP fine-grained param gather** | More frequent but smaller param all-gathers for better overlap, especially for MXFP8 recomputation | `megatron/core/distributed/distributed_data_parallel_config.py:229-238` |
| **PP even/odd group trick** | For PP=2, uses both pp_group and WORLD group for p2p ops enabling independent comm overlap | `megatron/core/pipeline_parallel/p2p_communication.py:66-77` |

### Advanced Communication Features Checklist

- [x] **Symmetric memory support**: Full implementation via `torch.distributed._symmetric_memory`. `SymmetricMemoryBuffer` and `SymmetricMemoryManager` classes. Evidence: `megatron/core/inference/symmetric_memory.py:1-185`
- [x] **Device API support**:
  - **Multimem**: Yes. Triton inline PTX `multimem.ld_reduce` and `multimem.st` with 128-bit granularity. Evidence: `megatron/core/inference/communication/torch_symm_triton/multimem_asm.py:20-100`
  - **LSA**: Underlying mechanism via `atom.global.release/acquire.sys.cas.b32`. Evidence: `megatron/core/inference/communication/torch_symm_triton/barrier.py:21-61`
  - **GIN**: Through NVSHMEM copy service for resharding. Evidence: `megatron/core/resharding/nvshmem_copy_service/service.py:18-20`
- [ ] **Copy Engine zero-SM collectives**: No direct CE-based zero-CTA collectives found
- [x] **NCCL User Buffer integration**: `nccl_ub` flag enables NCCL UB registration. SM usage: NVL=4-5 SMs, NVL+IB+SHARP=6 SMs, IB+SHARP=1 SM. Evidence: `megatron/core/distributed/distributed_data_parallel_config.py:118-133`, `megatron/core/nccl_allocator.py:1-300`
- [x] **PyTorch SymmetricMemory**: Uses `torch.distributed._symmetric_memory` module. Evidence: `megatron/core/inference/symmetric_memory.py:20-24`, `megatron/core/inference/communication/torch_symm_triton/collectives.py:20-22`
- [ ] **Alternative backend support**: No MSCCL++ or custom non-NCCL backends. UCC backend awareness exists for PP. Evidence: `p2p_communication.py:L67`
- [x] **NVSHMEM integration**: Full resharding service with pipelined execution, double buffering, chunked GPU-to-GPU copy. Evidence: `megatron/core/resharding/nvshmem_copy_service/` (20+ files)
- [x] **Symmetric AR for inference**: Three modes via TE: `two_shot`, `one_shot`, `multimem_all_reduce`. Evidence: `megatron/core/transformer/transformer_config.py:1021-1028`
- [x] **FSDP integration**: Megatron-FSDP with `optim`, `optim_grads`, `optim_grads_params` sharding strategies. Evidence: `megatron/core/distributed/distributed_data_parallel_config.py:90-238`

### Proposed New Communication kernel_types

| Tag | Representative File | Description |
|-----|---------------------|-------------|
| `nvls-multimem-allgather` | `megatron/core/inference/communication/torch_symm_triton/collectives.py` | Triton kernel using `multimem.st` for NVLS all-gather over NVLink |
| `nvls-multimem-reduce-scatter` | `megatron/core/inference/communication/torch_symm_triton/collectives.py` | Triton kernel using `multimem.ld_reduce` for NVLS reduce-scatter |
| `nvls-fused-rs-add-norm-ag` | `megatron/core/inference/communication/torch_symm_triton/fused_collectives.py` | Fused 5-op Triton kernel: RS + residual add + RMSNorm + AG in one launch |
| `nvls-variable-allgatherv` | `megatron/core/inference/communication/torch_symm_triton/variable_collectives.py` | Variable-count NVLS all-gather with auto 128/64-bit path selection |
| `nvls-variable-reduce-scatterv` | `megatron/core/inference/communication/torch_symm_triton/variable_collectives.py` | Variable-count NVLS reduce-scatter for MoE EP inference |
| `nccl-userbuffer-allreduce` | `megatron/core/nccl_allocator.py` | NCCL user-buffer registered collectives with symmetric memory pool |
| `nvshmem-chunked-copy` | `megatron/core/resharding/nvshmem_copy_service/kernels/chunked_kernel.cu` | NVSHMEM GPU-to-GPU batched copy: 128KB chunks, float4 vectorized |
| `fp32-accum-reduce-scatter` | `megatron/core/distributed/reduce_scatter_with_fp32_accumulation.py` | RS via all-to-all + local FP32 accumulation for precision |
| `symm-mem-barrier` | `megatron/core/inference/communication/torch_symm_triton/barrier.py` | CUDA graph-friendly inter-GPU barrier using atomic CAS on signal pads |
| `p2p-batched-isend-irecv` | `megatron/core/pipeline_parallel/p2p_communication.py` | Batched P2P via `batch_isend_irecv` with even/odd group trick |

### Proposed New Communication techniques

| Tag | Evidence | Description |
|-----|----------|-------------|
| `multimem-multicast-store` | `multimem_asm.py:112-145` | Push multicast write via `multimem.st` PTX over NVLink |
| `multimem-reduce-load` | `multimem_asm.py:52-90` | Pull reduction via `multimem.ld_reduce` PTX over NVLink |
| `fused-comm-compute-kernel` | `fused_collectives.py:114-208` | RS + residual_add + RMSNorm + AG in one Triton kernel |
| `signal-pad-atomic-barrier` | `barrier.py:64-116` | Zero-reset atomic CAS barrier for CUDA graph replay |
| `te-userbuffer-gemm-overlap` | `extensions/transformer_engine.py:810-843` | TE user-buffer GEMM+communication pipelining |
| `combined-1f1b-ep-overlap` | `combined_1f1b.py:24-54` | Per-layer interleaving to hide EP A2A behind compute |
| `nccl-symmetric-registration` | `nccl_allocator.py:111-140` | NCCL memory pool with symmetric registration for NVLS |
| `multi-group-mem-pool` | `nccl_allocator.py:276-299` | Single NCCL memory pool registered with multiple groups |
| `deferred-wgrad-stream-overlap` | `model_parallel_config.py:264-270` | Expert wgrad on separate CUDA stream overlapped with A2A |
| `nvshmem-pipelined-resharding` | `resharding/nvshmem_copy_service/service.py:35-63` | Full NVSHMEM resharding pipeline with double buffering |
| `hyper-comm-grid` | `hyper_comm_grid.py:33` | N-dimensional communication topology abstraction |

---

## Dimension 3: Parallelism Strategies

### Supported Parallelism Dimensions

| Dimension | Abbrev | Supported | Implementation File | Communication Pattern Triggered |
|-----------|--------|-----------|--------------------|---------------------------------|
| Tensor Parallel (TP) | `tp` | Yes | `megatron/core/tensor_parallel/layers.py:L770,L1134` | AllReduce (fwd/bwd), RS/AG (sequence parallel mode) |
| Pipeline Parallel (PP) | `pp` | Yes | `megatron/core/pipeline_parallel/schedules.py` | P2P Send/Recv between stages |
| Data Parallel (DP) | `dp` | Yes | `megatron/core/distributed/distributed_data_parallel.py:L22` | AllReduce or ReduceScatter of gradients |
| Context Parallel (CP) | `cp` | Yes | `megatron/core/parallel_state.py:L953-980`, TE attention | P2P ring, AllGather, AllToAll, A2A+P2P (hierarchical) |
| Expert Parallel (EP) | `ep` | Yes | `megatron/core/transformer/moe/token_dispatcher.py` | AllToAll (token dispatch/combine), AllGather |
| Sequence Parallel (SP) | - | Yes (coupled with TP) | `megatron/core/tensor_parallel/mappings.py:L276-377` | ReduceScatter fwd, AllGather bwd |
| Expert Tensor Parallel | `expt_tp` | Yes | `parallel_state.py:L1184-1197` | Independent TP group for experts |
| Virtual Pipeline Parallel (VP) | - | Yes | `schedules.py:L896` | Same P2P as PP, interleaved model chunks |
| PyTorch FSDP2 | - | Yes | `megatron/core/distributed/torch_fully_sharded_data_parallel.py:L28` | AllGather params fwd, ReduceScatter grads bwd |
| Megatron-FSDP | - | Yes | `megatron/core/distributed/fsdp/mcore_fsdp_adapter.py:L62` | AG/RS with DeviceMesh-based sharding |
| Distributed Optimizer | - | Yes | `parallel_state.py:L557` | ReduceScatter grads, AllGather updated params |
| Hybrid Data-Context Parallel | `dp_cp` | Yes | `parallel_state.py:L922`, `hybrid_cp_schedule.py` | Dynamic CP sizing per sub-sample |

### DeviceMesh Topology

The rank layout is governed by the `order` parameter in `initialize_model_parallel()` (default: `"tp-cp-ep-dp-pp"`, `parallel_state.py:L561`). The `RankGenerator` class (`L446-521`) uses `generate_masked_orthogonal_rank_groups()` (`L250-308`) to create process groups as orthogonal slices of an N-dimensional hyperrectangle.

**Core decomposition** (`L733-738`):
```
model_size = tensor_model_parallel_size * pipeline_model_parallel_size * context_parallel_size
data_parallel_size = world_size // model_size
```

**Two separate rank generators**:
1. **Decoder**: `RankGenerator(tp, ep=1, dp, pp, cp, order)` -- for attention/dense layers
2. **Expert**: `RankGenerator(tp=expert_tp, ep, dp=expert_dp, pp, cp=1, order)` -- for MoE layers

**HyperCommGrid** (`hyper_comm_grid.py:L33`): Generalized N-dimensional communication grid for arbitrary parallelism dimension combinations. Used by `BridgeCommunicator` for multi-module pipelines.

**Key process group combinations** (from `ProcessGroupCollection`, `process_groups_config.py:L27-60`):
- `tp`, `pp`, `mp` (=tp+pp), `cp`, `dp`, `ep`
- `tp_cp`, `dp_cp`, `tp_dp_cp`, `tp_ep`, `tp_ep_pp`
- `expt_tp`, `expt_dp`, `intra_dp_cp`, `intra_expt_dp`, `inter_dist_opt`
- Hierarchical CP groups (`hcp`)

### Pipeline Scheduling Strategies

| Schedule | Description | Bubble Rate | Evidence |
|----------|-------------|-------------|----------|
| **No Pipelining** | All microbatches run sequentially on single stage | 0% | `schedules.py:L592-691` |
| **1F1B (non-interleaved)** | Classic one-forward-one-backward steady state | (pp-1)/num_microbatches | `schedules.py:L2039-2179` |
| **Interleaved 1F1B** | Model split into V virtual chunks per PP stage | (pp-1)/(V*num_microbatches) | `schedules.py:L896-917` |
| **Combined 1F1B (EP overlap)** | Co-schedules fwd/bwd to overlap EP A2A with compute | Reduced comm exposure | `combined_1f1b.py:L24-54` |
| **Hybrid CP Schedule** | Dynamic per-sample CP sizing based on sequence length | Depends on workload balance | `hybrid_cp_schedule.py:L14` |
| **Tunable/Depth-first** | Controls microbatch grouping per VP stage | Tunable | `model_parallel_config.py:L344-360` |
| **Multi-Module Pipeline** | Pipelining across heterogeneous model modules | Varies | `multimodule_communicator.py:L110`, `bridge_communicator.py:L39` |

### Tensor Parallel Strategy

**Column Parallel** (`layers.py:L770-862`): Weight A partitioned along second dimension. Y_i = X * A_i. Forward: identity fwd, all-reduce bwd.

**Row Parallel** (`layers.py:L1134-1253`): Weight A partitioned along first dimension, input X along second. Y = sum(X_i * A_i). With sequence parallelism: output reduce-scattered along sequence dimension.

**Sequence Parallelism** (`mappings.py:L276-377`): Replaces all-reduce with reduce-scatter (fwd) + all-gather (bwd) along sequence dimension. Reduces memory by keeping only 1/TP of activations in LayerNorm/Dropout regions.

**All-to-All for Ulysses-style** (`mappings.py:L554-617`): `all_to_all_sp2hp` / `all_to_all_hp2sp` for sequence-to-hidden and hidden-to-sequence conversions.

### Context Parallel / Ring Attention

Four CP communication types (`transformer_config.py:L879-893`):
- `"p2p"`: Ring-exchange KV chunks with async P2P, overlaps with attention
- `"all_gather"`: Full sequence KV all-gather before attention (synchronous)
- `"a2a"`: DeepSpeed Ulysses style -- scatter heads across CP, gather full sequence
- `"a2a+p2p"`: Hierarchical -- A2A within NVLink, P2P across InfiniBand

CP is implemented through TransformerEngine (`TEDotProductAttention`). Native MCore `DotProductAttention` asserts `context_parallel_size == 1`.

**Hierarchical CP** (`parallel_state.py:L967-980`): Multi-level process groups matching hardware topology.

**Hybrid Context Parallelism** (`hybrid_cp_schedule.py`): `BalancedCPScheduler` dynamically assigns different CP sizes per sub-sample based on sequence length using power-of-2 GPU counts.

### Expert Parallel / MoE

Three token dispatcher strategies:
1. `MoEAllGatherTokenDispatcher`: AllGather across TP*EP domain
2. `MoEAlltoAllTokenDispatcher`: AllToAll across EP + AG/RS across TP
3. `MoEFlexTokenDispatcher`: Flexible dispatcher supporting DeepEP and HybridEP backends

**DeepEP Integration** (`fused_a2a.py:L1-17`): Uses `deep_ep.Buffer` for fused all-to-all dispatch/combine with NVLink and RDMA configurations.

**HybridEP** (`token_dispatcher.py:L1431-1438`): Alternative backend via `hybrid_ep_dispatch`/`hybrid_ep_combine`.

### Proposed New Parallelism techniques

| Tag | Evidence | Description |
|-----|----------|-------------|
| `multi-module-pipeline` | `bridge_communicator.py:L39-47`, `multimodule_communicator.py:L110` | Pipelining across heterogeneous modules with bridge communicators |
| `hyper-comm-grid` | `hyper_comm_grid.py:L33-100` | N-dimensional communication grid for arbitrary parallelism |
| `combined-1f1b-ep-overlap` | `combined_1f1b.py:L24-54` | Per-layer fwd/bwd interleaving to hide EP A2A |
| `hybrid-context-parallel` | `hybrid_cp_schedule.py:L14-53` | Per-sample dynamic CP sizing for variable-length workloads |
| `ucc-backend-pp` | `parallel_state.py:L1027-1078` | Zero-SM pipeline communication via UCC backend |
| `sharp-dp-reduction` | `parallel_state.py:L699-920` | InfiniBand SHARP for hardware-accelerated DP collectives |
| `distributed-optimizer-instances` | `parallel_state.py:L557, L866-896` | Partitioned DP domain with intra/inter partial DP groups |
| `megatron-fsdp-ep` | `mcore_fsdp_adapter.py:L391-435` | DeviceMesh FSDP with separate sharding for expert/non-expert params |

---

## Dimension 4: Memory Management

### Memory Component Analysis

| Component | Storage Format | Sharding Strategy | Communication Kernel Triggered |
|-----------|---------------|-------------------|---------------------------------|
| **Parameters** | BF16 (2B), or FP8/NVFP4 (1/0.5B) | TP shards across TP group; PP splits layers; DP replicates (or shards with DistOpt) | `all_gather_into_tensor` for param reconstruction |
| **Gradients** | BF16 or FP32 (via `grad_reduce_in_fp32`) | Contiguous `grad_data` buffer; DP reduce-scatter (DistOpt) or all-reduce (vanilla DDP) | `reduce_scatter_tensor` (DistOpt) or `all_reduce` (DDP) |
| **Optimizer States (momentum)** | FP32 (4B) default; BF16 via `exp_avg_dtype` | Sharded across DP ranks with DistOpt | None (local to each rank's shard) |
| **Optimizer States (variance)** | FP32 (4B) default; configurable via `exp_avg_sq_dtype` | Same as momentum | None |
| **FP32 Master Weights** | FP32 (4B); can store only "remainders" (2B) via `store_param_remainders` | Sharded across DP ranks with DistOpt | None |
| **Activations** | BF16 (2B); offloadable to CPU | Partitioned across TP via SP; distributable via `distribute_saved_activations` | TP AG/RS for SP; CPU D2H/H2D for offloading |

**Memory formula** (`theoretical_memory_usage.py:L268`): `18 if not use_distributed_optimizer else 6 + (12 / data_parallel_size)` bytes per parameter.

### Activation Checkpointing Strategies

| Strategy | Description | Memory-Compute Tradeoff | Evidence |
|----------|-------------|------------------------|----------|
| **Full recompute, uniform** | Divides layers into chunks; all layers recomputed in backward | Saves ~all activation memory; ~33% compute overhead | `megatron/core/recompute.py:L139-148` |
| **Full recompute, block** | Checkpoints first N layers; remaining store activations | Partial savings; reduced overhead vs uniform | `megatron/core/recompute.py:L149-163` |
| **Selective recompute** | Recomputes specific submodules (configurable: `core_attn`, `moe_act`, `layernorm`, `mla_up_proj`, `mlp`, `moe`, `shared_experts`) | Best efficiency -- recomputes memory-intensive but compute-light ops | `transformer_config.py:L472-513` |
| **Output-discarding (`CheckpointWithoutOutput`)** | Discards forward output, recomputes on demand in backward | Zero-copy storage sharing via C++ extension | `tensor_parallel/random.py:L652-736` |
| **Distribute saved activations** | Splits checkpointed activations across TP group | Reduces per-GPU memory by TP factor; adds one AG in backward | `tensor_parallel/random.py:L585-612` |
| **Partial activation checkpointing** | Controls how many microbatches skip full recompute in interleaved pipeline | Reduces recompute when pipeline bubble allows | `model_parallel_config.py:L152-157` |

### Gradient Accumulation

- **Mechanism**: `num_microbatches = global_batch_size / (micro_batch_size * data_parallel_size)` (`num_microbatches_calculator.py:L360-393`)
- **Communication frequency**: Deferred until last microbatch. DDP enters `no_sync()` context (`distributed_data_parallel.py:L479-490`) for intermediate microbatches
- **Fused gradient accumulation**: `gradient_accumulation_fusion` fuses wgrad accumulation into GEMM kernel via `fused_weight_gradient_mlp_cuda` (requires APEX)

### Distributed Optimizer (ZeRO-style)

`DistributedOptimizer` (`megatron/core/optimizer/distrib_optimizer.py:L102`) implements ZeRO-1/2-style:

1. **Contiguous buffers**: All params remapped into contiguous `param_data` and `grad_data` tensors (`param_and_grad_buffer.py:L1116-1127`)
2. **Reduce-scatter for gradients**: Each DP rank receives its 1/N shard (`param_and_grad_buffer.py:L556-722`)
3. **Local optimizer step**: Adam runs on owned shard only (`distrib_optimizer.py:L2661-2705`)
4. **All-gather for params**: Updated shards all-gathered to reconstruct full params (`param_and_grad_buffer.py:L351-492`)

**Memory savings**: Without DistOpt: 18B/param. With DistOpt: `6 + 12/N` B/param (N = DP size).

**Partial DistOpt** (`distributed_data_parallel_config.py:L34-37`): `num_distributed_optimizer_instances > 1` shards across subsets of DP ranks.

### Megatron-FSDP

Four sharding strategies (`megatron_fsdp.py:L106`):

| Strategy | ZeRO Equiv | What is Sharded |
|----------|-----------|----------------|
| `no_shard` | DDP | Nothing (replicated) |
| `optim` | ZeRO-1 | Optimizer states + main weights |
| `optim_grads` | ZeRO-2 | Gradients + optimizer states |
| `optim_grads_params` | ZeRO-3 | Parameters + gradients + optimizer states |

### CPU Offload

**Activation offloading** (`model_parallel_config.py:L371-396`): `cpu_offloading` with configurable layers, double-buffering for overlap, integrated via TE `get_cpu_offload_context`.

**Optimizer state offloading** (`optimizer_config.py:L343-365`): `HybridDeviceOptimizer` splits parameters between CPU and GPU based on `offload_fraction`. Pinned memory and overlapped D2H/H2D transfers.

### Custom Memory Management

**NCCL Allocator** (`nccl_allocator.py`): Custom CUDA allocator using `ncclMemAlloc`/`ncclMemFree` via PyTorch pluggable allocator API. Enables NVLS algorithm. `MultiGroupMemPoolAllocator` for multi-group registration.

**Contiguous Buffers** (`param_and_grad_buffer.py`): Single contiguous tensors for all params/grads. Bucket-based partitioning. NVFP4 dual-buffer layout. MXFP8 shared buffers.

### Memory Estimation (Reference: Llama 70B on 64 GPUs, TP=8, PP=1, DP=8)

| Component | No Optimization | With DistOpt (TP=8, DP=8) |
|-----------|----------------|---------------------------|
| Parameters (BF16) | ~17.5 GB | 17.5 GB (TP-sharded) |
| Gradients (BF16) | 17.5 GB | ~2.2 GB (RS gives 1/DP shard) |
| FP32 Master Weights | 35 GB | ~4.4 GB (sharded) |
| Adam Momentum (FP32) | 35 GB | ~4.4 GB (sharded) |
| Adam Variance (FP32) | 35 GB | ~4.4 GB (sharded) |
| Activations (selective) | ~10-20 GB | ~5-10 GB (SP + selective) |
| **Total** | **~158 GB (OOM)** | **~38-44 GB (fits H100 80GB)** |

---

## Dimension 5: Precision Management

### FP8 Scaling Strategies Found

| Strategy | Class Name | Granularity | Data Formats | Scale Factor Type | GPU Support | Evidence |
|----------|-----------|-------------|--------------|-------------------|-------------|----------|
| **Delayed Scaling** | `TEDelayedScaling` | Per-tensor | E4M3 (fwd+bwd) or HYBRID (E4M3 fwd, E5M2 grad) | FP32 from amax history window | Hopper (SM90+) | `fp8_utils.py:556`, `extensions/transformer_engine.py:2871-2904` |
| **Current Scaling** | `Float8CurrentScaling` | Per-tensor | E4M3 or HYBRID | FP32 from current-iteration amax | Hopper (SM90+) | `fp8_utils.py:562`, requires TE >= 2.2.0 |
| **Block Scaling** | `Float8BlockScaling` | 1x128 / 128x128 | E4M3 or HYBRID | Per-block FP32 scales | Hopper (SM90+) | `fp8_utils.py:566`, requires TE >= 2.3.0 |
| **MXFP8 (Microscaling)** | `MXFP8BlockScaling` | 32-element groups | E4M3 data + E8M0 scales | E8M0 (8-bit exponent-only) | **Blackwell (SM100+)** | `fp8_utils.py:570`, `enums.py:17` |
| **Custom** | User-provided factory | User-defined | User-defined | User-defined | Any | `fp8_utils.py:573-575`, requires TE >= 2.9.0 |
| **NVFP4** | `NVFP4BlockScaling` | Block (E2M1 data) | E2M1 (4-bit) + E4M3 block scales + FP32 global | Two-level scaling | **Blackwell (SM100+)** | `fp4_utils.py:88-127`, requires TE >= 2.7.0 |

### Precision per Training Component

| Component | Forward Pass | Backward Pass | Optimizer Step | Evidence |
|-----------|-------------|---------------|----------------|----------|
| Linear weights | FP8 E4M3 (when enabled); BF16 otherwise | FP8 E4M3 or E5M2 for grad | FP32 master weights | `transformer_config.py:518` |
| Linear activations | FP8 E4M3 | FP8 E4M3 or E5M2 (HYBRID) | N/A | `transformer_config.py:522-523` |
| Weight gradients | N/A | FP8 if `fp8_wgrad=True` (default) | N/A | `transformer_config.py:562-564` |
| Dot-product attention | FP8 if `fp8_dot_product_attention=True` | FP8 if enabled | N/A | `transformer_config.py:566-567` |
| Activation storage | FP8 if `activation_func_fp8_input_store=True` | Cast back to original precision | N/A | `transformer_config.py:204-206` |
| Attention softmax | FP32 (always upcast) | FP32 | N/A | `fused_softmax.py:255` |
| Optimizer states | N/A | N/A | FP32 (Adam m/v) | Standard mixed precision |
| First/last N layers | BF16 (when `first_last_layers_bf16=True`) | BF16 | FP32 | `fp8_utils.py:513-528` |

### TransformerEngine Integration

FP8 support is **entirely delegated to NVIDIA TransformerEngine**, with Megatron providing orchestration:

1. **Module Wrapping**: `TELinear` (L732), `TEColumnParallelLinear` (L1226), `TERowParallelLinear` (L1342), `TEDotProductAttention` (L1452), `TEGroupedLinear` (L1775) -- all in `extensions/transformer_engine.py`
2. **Context Manager**: `get_fp8_context()` (`fp8_utils.py:596-654`) -- delayed scaling uses single outer context; current/block/mxfp8 uses per-layer context
3. **Per-Module Quantization Override**: `TEQuantizationRecipe` (`transformer_engine.py:94-331`) enables per-layer precision control
4. **Amax Reduction**: `get_amax_reduction_group()` (`parallel_state.py:1552-1574`) -- reduces across DP+TP+CP groups

### FP8 Communication Integration

- [x] **FP8 AllGather (param gather)**: `fp8_param_gather=True` keeps params in FP8 for all-gather, reducing volume by 2x vs BF16. Evidence: `distributed_data_parallel_config.py:78-80`
- [x] **FP4 AllGather (param gather)**: `fp4_param_gather=True` reduces volume by 4x vs BF16. Evidence: `distributed_data_parallel_config.py:82-84`
- [ ] **FP8 ReduceScatter**: No direct FP8 gradient reduce-scatter. `reduce_scatter_with_fp32_accumulation` sends lower-precision but accumulates in FP32
- [ ] **NVLink-SHARP FP8 in-switch reduction**: SHARP operates on standard precision (BF16/FP32), not FP8
- **Volume reduction**: FP8 param AG: 50%, FP4 param AG: 75%, gradient comm: no reduction

### Loss Scaling

1. **`ConstantGradScaler`** (`grad_scaler.py:43-58`): Fixed scale factor
2. **`DynamicGradScaler`** (`grad_scaler.py:61-166`): Adaptive for FP16 only. Growth factor 2.0, backoff 0.5
3. **BF16 training**: No loss scaling needed (8 exponent bits)

### MXFP8 Support

**Training** (via TransformerEngine): Configured with `fp8_recipe='mxfp8'`. 32-element alignment. Supports `fp8_dot_product_attention`. MXFP8 param gather via `reuse_grad_buf_for_mxfp8_param_ag`. FSDP2 fine-grained param gather for MXFP8 dual-representation (rowwise fwd / columnwise bwd).

**Inference** (standalone Megatron-Core):
- Custom Triton kernel `_mxfp8_quant_swizzle_kernel` (`inference/quantization/mxfp8_quantize.py:38-157`): Fused BF16-to-FP8-E4M3 quantization with cuBLAS SWIZZLE_32_4_4 scale layout
- `MXFP8Tensor` wrapper with FlashInfer and Triton backends
- Fused MoE kernels: `_permute_quantize_mxfp8_kernel` for fused permutation + quantization

### Proposed New Precision techniques

| Tag | Evidence | Description |
|-----|----------|-------------|
| `fp8-delayed-scaling` | `fp8_utils.py:556`, `transformer_engine.py:2871-2904` | Per-tensor scaling from historical amax window |
| `fp8-current-scaling` | `fp8_utils.py:562` | Per-tensor scaling from current-iteration amax |
| `fp8-block-scaling` | `fp8_utils.py:566` | 1x128/128x128 block-level FP32 scales |
| `mxfp8-training` | `fp8_utils.py:570`, `enums.py:17` | Blackwell-native 32-element E8M0 microscaling |
| `nvfp4-training` | `fp4_utils.py:88-127` | Blackwell-native 4-bit training with two-level scaling |
| `per-module-quantization` | `transformer_engine.py:94-331` | Per-layer precision control via quantization recipe overrides |
| `fp8-param-gather` | `distributed_data_parallel_config.py:78-80` | FP8 AllGather reducing communication volume 50% |
| `mxfp8-fused-quantize` | `inference/quantization/mxfp8_quantize.py:38-157` | Triton kernel for quantize + cuBLAS scale swizzle |

---

## Dimension 6: Profiling and Observability

### Built-in Profiling Capabilities

| Feature | Supported | Integration Method | Evidence |
|---------|-----------|-------------------|----------|
| Nsight Systems (nsys) | Yes | CUDA Profiler API start/stop gated by `--profile`, `--profile-step-start/end` | `megatron/training/training.py:3411` |
| PyTorch Profiler | Yes | `torch.profiler.profile()` with schedule, Chrome trace, Chakra trace | `megatron/training/training.py:3356-3367` |
| NVTX Annotations | Yes | `nvtx_range_push()`/`nvtx_range_pop()` with global enable, `nvtx_decorator()` | `megatron/core/utils.py:2432-2565` |
| NCCL Flight Recorder | Yes | `TORCH_FR_DUMP_TEMP_FILE`, `TORCH_NCCL_TRACE_BUFFER_SIZE`, 4+ env vars | `megatron/training/initialize.py:271-308` |
| Straggler Detector | Yes | CUDA event timing of GEMM/data-loading, runtime HTTP toggle on rank 0, min/max TFLOP/s | `megatron/core/utils.py:1310-1730` |
| GPU Sniff Test | Yes | Micro-benchmarks for GEMM throughput, all-reduce, reduce-scatter, send/recv bandwidth | `megatron/training/gpu_sniff_test.py:1-60` |
| Activation Logging | Yes | Forward hooks on all linear layers; tokens-per-expert for MoE | `megatron/training/activation_logging.py:113-298` |
| Gradient (dgrad) Logging | Yes | Backward hooks on all linear layers capture grad_input/grad_output | `megatron/training/dgrad_logging.py:52-126` |
| Memory Snapshot | Yes | `torch.cuda.memory._snapshot()` to pickle | `megatron/training/training.py:2598-2603` |
| Chakra Execution Trace | Yes | `ExecutionTraceObserver` for Chakra ET format | `megatron/training/training.py:3346-3349` |
| Energy Monitor | Yes | NVML `nvmlDeviceGetTotalEnergyConsumption()`, all-reduced across ranks | `megatron/core/energy_monitor.py:70-85` |
| Profile Rank Selection | Yes | `--profile-ranks` limits profiling to specific ranks | `megatron/training/config/common_config.py:53-54` |

### Performance Metrics

| Metric | Calculation Method | File Path |
|--------|-------------------|-----------|
| Throughput (TFLOP/s/GPU) | `num_floating_point_operations() / (elapsed_time * 1e12 * world_size)` | `training.py:2608-2615` |
| FLOPs per batch | Closed-form accounting for QKV, MLP, MoE, MLA, MTP, embeddings, logits; THD ragged support | `training.py:411-470` |
| Energy per iteration | NVML via `EnergyMonitor.lap()`, all-reduced across ranks | `energy_monitor.py:70-85` |
| Power per GPU | `energy / elapsed_time` | `training.py:2648` |
| GPU temp, power, utilization, clock | `torch.cuda.temperature/power_draw/utilization/clock_rate` in StragglerDetector | `utils.py:1577-1580` |
| Theoretical memory | Closed-form per shard accounting for TP/PP/EP/DP and MoE | `theoretical_memory_usage.py:12-458` |
| MoE load balancing | Per-layer accumulation, all-reduced, mean + optional percentiles | `transformer/moe/moe_logging.py:94-380` |
| RL token throughput | `tokens_per_sec`, `compute_tokens_per_sec`, `packing_efficiency` | `rl/rl_utils.py:343-430` |

### Logging Infrastructure

**Timer System** (`timers.py:1-486`): Named `Timer` instances with 3 log levels (0: iteration, 1: once-per-iter, 2: per-microbatch). Each `start()`/`stop()` calls `torch.cuda.synchronize()`. Reporting: `max`/`minmax`/`all` across ranks via `all_gather_into_tensor`. Direct TensorBoard and W&B output.

**TensorBoard**: `--tensorboard-dir` writes loss, grad-norm, LR, throughput, iteration-time, memory stats, timers, MoE metrics. Chrome trace export.

**Weights & Biases** (`wandb_utils.py`): Same scalar metrics as TensorBoard plus checkpoint artifact tracking.

**OneLogger** (`one_logger_utils.py`): NVIDIA E2E metrics: iteration times, throughput, checkpoint duration, SLURM metadata, parallelism config.

### NVTX Annotation Coverage

| Component | Annotated Operations |
|-----------|---------------------|
| Pipeline Parallel | `warmup`, `steady`, `cooldown`, `misc` phases; per-microbatch fwd/bwd |
| Attention | `qkv`, `adjust_key_value`, `rotary_pos_emb`, `core_attention`, `output_gate` |
| MLP | `linear_fc1`, `activation`, `linear_fc2` |
| MoE | `delayed_expert_wgrad` |
| SSM (Gated Delta Net) | `in_proj`, `conv1d`, `prepare_qkv`, `gated_delta_rule`, `out_proj` |
| Inference Engine | `Prefill`, `Decode`, `bookkeeping`, `detokenization`, all major stages |

### Recommended Profiling Dimensions for KernelWiki

| Dimension | What It Measures | Tool | Key Metrics |
|-----------|-----------------|------|-------------|
| End-to-end Step Time | Total wall-clock per training iteration | Megatron Timers (level 0) | `elapsed_time_per_iteration` |
| Compute Utilization | Fraction of theoretical peak FLOPs | `--log-throughput` + Straggler Detector | TFLOP/s/GPU |
| Comm/Compute Overlap | How well NCCL overlaps with compute | nsys + NVTX ranges | `forward-backward` vs sum of components |
| Pipeline Bubble | Idle time in PP phases | nsys with NVTX ranges | bubble fraction = 1 - compute/wall |
| Memory Pressure | Peak GPU memory and fragmentation | `report_memory()`, snapshot pickle | max_allocated, reserved |
| Straggler Detection | Rank-level performance heterogeneity | StragglerDetector, GPU Sniff Test | Min/Max TFLOP/s, outlier ranks |
| MoE Load Balance | Expert utilization uniformity | MoE Metrics Tracker | `load_balancing_loss`, TPE distribution |
| Energy Efficiency | Power and energy per step | EnergyMonitor (NVML) | J/iter/GPU, W/GPU |
| Data Pipeline Latency | `get_batch()` time vs compute | StragglerDetector bdata mode | `batch_delta` |
| Comm Fabric Health | NCCL operation performance | Flight Recorder | Trace dumps on timeout |

### Proposed New Profiling techniques

| Tag | Evidence | Description |
|-----|----------|-------------|
| `straggler-detection` | `utils.py:1310-1730` | CUDA-event-timed GEMM/data-loading with min/max TFLOP/s, HTTP toggle |
| `gpu-sniff-test` | `gpu_sniff_test.py:1-60` | Pre-training micro-benchmarks for GEMM/collective bandwidth |
| `energy-monitoring` | `energy_monitor.py:70-85` | NVML energy/power tracking per GPU per iteration |
| `activation-logging` | `activation_logging.py:113-298` | Forward hook capture of all linear layer I/O |
| `gradient-logging` | `dgrad_logging.py:52-126` | Backward hook capture of all linear layer gradients |
| `nccl-flight-recorder` | `initialize.py:271-308` | NCCL trace buffer for failure diagnosis |
| `chakra-trace` | `training.py:3346-3349` | Chakra ET format execution traces |

---

## Synthesis: Expansion Decision Summary

### S.1 Library Classification

| Property | Value |
|----------|-------|
| Library | Megatron-LM |
| GitHub URL | NVIDIA/Megatron-LM |
| Type | **full-stack** (training-orchestration + training-compute + inference) |
| Contains CUDA Kernels | Yes (1 CUDA + 82 Triton JIT kernels), but primarily orchestrates upstream libraries (TE, apex, FlashInfer) |
| Primary Knowledge Dimensions | Dim 3 (Parallelism), Dim 2 (Communication), Dim 4 (Memory) |
| Recommended KernelWiki Priority | **P0** (core training framework -- the reference implementation for large-scale distributed training) |

### S.2 Proposed Tags (for controlled vocabulary YAML)

```yaml
kernel_types:
  # New from Megatron-LM
  - activation-backward       # JIT-fused backward for gated activations (SwiGLU, GeGLU, GeLU)
  - loss-backward              # Cross-entropy gradient with TP AllReduce fusion
  - softmax-backward           # Apex CUDA softmax backward (causal, masked, unmasked)
  - rope-backward              # Triton backward for MLA YARN RoPE
  - moe-routing-backward       # Triton backward for MoE routing index conversion
  - persistent-gemm            # Triton persistent matmul for batch-invariant workloads
  - rmsnorm-backward           # Triton backward for batch-invariant RMSNorm
  - moe-activation-stash       # Triton paged MoE activation stashing
  - fused-residual             # JIT-fused bias+dropout+residual add
  - ssm-scan                   # Mamba/SSD forward scan Triton kernels
  - kv-cache-append            # Scatter K/V to paged KV cache blocks
  - moe-fused-gemm             # vLLM-style fused MoE grouped GEMM
  - moe-permute                # Token permutation/unpermutation for MoE dispatch
  - mxfp8-quantize             # MXFP8 quantize with cuBLAS scale swizzle
  - speculative-verify         # Speculative decoding KV-cache rewind and verification
  - nvls-multimem-allgather    # Triton NVLS all-gather via multimem.st
  - nvls-multimem-reduce-scatter  # Triton NVLS reduce-scatter via multimem.ld_reduce
  - nvls-fused-rs-add-norm-ag  # Fused RS+residual+RMSNorm+AG single kernel
  - nvshmem-chunked-copy       # NVSHMEM GPU-to-GPU batched copy
  - fp32-accum-reduce-scatter  # RS via all-to-all + local FP32 accumulation
  - symm-mem-barrier           # CUDA graph-friendly inter-GPU atomic CAS barrier
  - p2p-batched-isend-irecv    # Batched P2P send/recv for pipeline parallel

techniques:
  # New from Megatron-LM — Communication
  - multimem-multicast-store   # Push multicast write via multimem.st PTX
  - multimem-reduce-load       # Pull reduction via multimem.ld_reduce PTX
  - fused-comm-compute-kernel  # RS+compute+AG in one Triton kernel
  - signal-pad-atomic-barrier  # Zero-reset atomic CAS barrier for CUDA graphs
  - te-userbuffer-gemm-overlap # TE user-buffer GEMM+comm pipelining
  - combined-1f1b-ep-overlap   # Per-layer fwd/bwd interleaving hiding EP A2A
  - nccl-symmetric-registration  # NCCL memory pool with symmetric registration
  - deferred-wgrad-stream-overlap  # Expert wgrad on separate CUDA stream
  - nvshmem-pipelined-resharding  # NVSHMEM resharding with double buffering
  # New from Megatron-LM — Parallelism
  - multi-module-pipeline      # Pipelining across heterogeneous model modules
  - hyper-comm-grid            # N-dimensional communication topology abstraction
  - hybrid-context-parallel    # Per-sample dynamic CP sizing
  - ucc-backend-pp             # Zero-SM pipeline communication via UCC
  - sharp-dp-reduction         # InfiniBand SHARP for DP collectives
  - distributed-optimizer-instances  # Partitioned DP domain optimizer sharding
  - megatron-fsdp-ep           # DeviceMesh FSDP with expert/non-expert sharding
  # New from Megatron-LM — Precision
  - fp8-delayed-scaling        # Per-tensor scaling from historical amax window
  - fp8-current-scaling        # Per-tensor scaling from current-iteration amax
  - fp8-block-scaling          # Block-level FP32 scales (1x128 / 128x128)
  - mxfp8-training             # Blackwell-native 32-element E8M0 microscaling
  - nvfp4-training             # Blackwell-native 4-bit training with two-level scaling
  - per-module-quantization    # Per-layer precision control via quantization recipes
  - fp8-param-gather           # FP8 AllGather reducing comm volume 50%
  - mxfp8-fused-quantize       # Triton kernel for quantize + scale swizzle
  # New from Megatron-LM — Profiling
  - straggler-detection        # CUDA-event-timed GEMM with HTTP toggle
  - gpu-sniff-test             # Pre-training GEMM/collective micro-benchmarks
  - energy-monitoring          # NVML energy/power tracking per iteration
  - nccl-flight-recorder       # NCCL trace buffer for failure diagnosis

hardware_features:
  # New from Megatron-LM
  - nvls                       # NVLink symmetric memory (NCCL 2.27+)
  - multimem                   # NVLink multimem.ld_reduce / multimem.st PTX
  - nvshmem                    # NVSHMEM GPU-to-GPU memory access
  - nccl-user-buffer           # NCCL user buffer registration for reduced SM usage
  - sharp                      # InfiniBand SHARP in-network reduction

source_categories:
  # New
  - training-framework         # Full-stack distributed training orchestration
```

### S.3 Wiki Page Topics

| # | Wiki Subdirectory | Proposed Page ID | Title | Source Evidence | Related Existing KernelWiki Pages |
|---|-------------------|------------------|-------|----------------|-----------------------------------|
| 1 | training/ | training-distributed-optimizer | Megatron Distributed Optimizer: ZeRO-style Parameter Sharding | `distrib_optimizer.py`, `param_and_grad_buffer.py` | (memory management) |
| 2 | training/ | training-activation-checkpointing | Selective Activation Recomputation in Training | `recompute.py`, `transformer_config.py:472-513` | (memory management) |
| 3 | training/ | training-fp8-recipes | FP8 Training Recipes: Delayed, Current, Block, MXFP8 | `fp8_utils.py`, `fp4_utils.py` | (precision, quantization) |
| 4 | training/ | training-fused-activations | Fused Activation Backward Kernels (SwiGLU, GeGLU, GeLU) | `fused_bias_swiglu.py`, `fused_bias_geglu.py` | (kernel fusion) |
| 5 | communication/ | comm-nvls-triton | NVLS Multicast Collectives via Triton Inline PTX | `torch_symm_triton/collectives.py`, `multimem_asm.py` | (symmetric-memory) |
| 6 | communication/ | comm-tp-overlap | Tensor Parallel Communication-Compute Overlap | `model_parallel_config.py:178-250`, `transformer_engine.py:810-843` | (compute-comm-overlap) |
| 7 | communication/ | comm-nccl-allocator | NCCL User Buffer Allocator for SM-Efficient Collectives | `nccl_allocator.py` | (nccl, memory) |
| 8 | communication/ | comm-nvshmem-resharding | NVSHMEM Pipelined Tensor Resharding | `resharding/nvshmem_copy_service/` | (nvshmem) |
| 9 | parallelism/ | parallel-megatron-tp | Megatron-Style Tensor Parallelism: Column/Row Parallel | `tensor_parallel/layers.py`, `mappings.py` | (tensor-parallel) |
| 10 | parallelism/ | parallel-pipeline-schedules | Pipeline Parallel Schedules: 1F1B, Interleaved, Combined | `schedules.py`, `combined_1f1b.py` | (pipeline-parallel) |
| 11 | parallelism/ | parallel-context-parallel | Context Parallelism: Ring Attention, Ulysses, Hybrid CP | `parallel_state.py:922-980`, `hybrid_cp_schedule.py` | (context-parallel) |
| 12 | parallelism/ | parallel-moe-dispatch | MoE Token Dispatch: AllGather, AllToAll, DeepEP, HybridEP | `token_dispatcher.py`, `fused_a2a.py` | (moe, expert-parallel) |
| 13 | parallelism/ | parallel-hyper-comm-grid | HyperCommGrid: N-Dimensional Parallelism Topology | `hyper_comm_grid.py`, `bridge_communicator.py` | (multi-module) |

### S.4 Repository Mappings (slug -> org/repo)

```python
# For the PR candidate search script
"megatron-lm": "NVIDIA/Megatron-LM",

# For the PR page generation script
"megatron-lm": "NVIDIA/Megatron-LM",
```

### S.5 Keyword-to-Tag Mappings (for automated PR tagger)

```python
# keyword -> kernel_type tag
"swiglu": "activation-backward",
"geglu": "activation-backward",
"gelu": "activation-backward",
"fused_bias": "activation-backward",
"cross_entropy": "loss-backward",
"softmax": "softmax-backward",
"rope": "rope-backward",
"rotary": "rope-backward",
"mla_yarn": "rope-backward",
"paged_stash": "moe-activation-stash",
"persistent_matmul": "persistent-gemm",
"batch_invariant": "persistent-gemm",
"rmsnorm": "rmsnorm-backward",
"kv_cache": "kv-cache-append",
"kv_append": "kv-cache-append",
"fused_moe": "moe-fused-gemm",
"grouped_gemm": "moe-fused-gemm",
"token_permut": "moe-permute",
"mxfp8": "mxfp8-quantize",
"speculative": "speculative-verify",
"mtp_utils": "speculative-verify",
"multimem_all_gather": "nvls-multimem-allgather",
"multimem_reduce_scatter": "nvls-multimem-reduce-scatter",
"nvshmem": "nvshmem-chunked-copy",
"symm_mem": "symm-mem-barrier",
"p2p_comm": "p2p-batched-isend-irecv",

# keyword -> technique tag
"comm_overlap": "te-userbuffer-gemm-overlap",
"ub_overlap": "te-userbuffer-gemm-overlap",
"tp_comm_overlap": "te-userbuffer-gemm-overlap",
"combined_1f1b": "combined-1f1b-ep-overlap",
"overlap_moe": "combined-1f1b-ep-overlap",
"nccl_ub": "nccl-symmetric-registration",
"nccl_allocator": "nccl-symmetric-registration",
"multi_group_mem_pool": "nccl-symmetric-registration",
"delay_wgrad": "deferred-wgrad-stream-overlap",
"defer.*wgrad": "deferred-wgrad-stream-overlap",
"hybrid_cp": "hybrid-context-parallel",
"balanced_cp": "hybrid-context-parallel",
"hyper_comm": "hyper-comm-grid",
"bridge_communicator": "multi-module-pipeline",
"multimodule": "multi-module-pipeline",
"ucc_backend": "ucc-backend-pp",
"sharp": "sharp-dp-reduction",
"dist_opt_instances": "distributed-optimizer-instances",
"megatron_fsdp": "megatron-fsdp-ep",
"fp8_recipe": "fp8-delayed-scaling",
"delayed_scaling": "fp8-delayed-scaling",
"current_scaling": "fp8-current-scaling",
"block_scaling": "fp8-block-scaling",
"mxfp8": "mxfp8-training",
"nvfp4": "nvfp4-training",
"fp8_param_gather": "fp8-param-gather",
"fp4_param_gather": "fp8-param-gather",
"quantization_recipe": "per-module-quantization",
"straggler": "straggler-detection",
"gpu_sniff": "gpu-sniff-test",
"energy_monitor": "energy-monitoring",
"flight_recorder": "nccl-flight-recorder",

# keyword -> hardware_feature tag
"symmetric_memory": "nvls",
"symm_mem": "nvls",
"NVLS": "nvls",
"multimem": "multimem",
"ld_reduce": "multimem",
"nvshmem": "nvshmem",
"NVSHMEM": "nvshmem",
"nccl_ub": "nccl-user-buffer",
"ncclMemAlloc": "nccl-user-buffer",
"SHARP": "sharp",
"sharp": "sharp",
```

### S.6 PR Search Keywords (for candidate ledger)

```yaml
keywords_used:
  # Compute kernels
  - swiglu
  - geglu
  - gelu
  - fused_bias
  - cross_entropy
  - softmax
  - rope
  - rotary
  - mla_yarn
  - persistent_matmul
  - batch_invariant
  - rmsnorm
  - paged_stash
  - ssm
  - mamba
  - causal_conv
  # Communication
  - comm_overlap
  - tp_comm_overlap
  - ub_overlap
  - userbuffer
  - nccl_ub
  - nccl_allocator
  - symmetric_memory
  - symm_mem
  - multimem
  - nvshmem
  - resharding
  - p2p_comm
  - reduce_scatter
  - allgather
  - allreduce
  - alltoall
  # Parallelism
  - tensor_parallel
  - pipeline_parallel
  - context_parallel
  - expert_parallel
  - sequence_parallel
  - combined_1f1b
  - hybrid_cp
  - hyper_comm
  - bridge_communicator
  - multimodule
  - DeviceMesh
  - distributed_optimizer
  - megatron_fsdp
  - deepep
  - hybridep
  # Memory
  - activation_checkpoint
  - recompute
  - selective_recompute
  - cpu_offload
  - grad_accumulation
  - param_and_grad_buffer
  # Precision
  - fp8
  - mxfp8
  - nvfp4
  - delayed_scaling
  - current_scaling
  - block_scaling
  - fp8_param_gather
  - quantization_recipe
  - amax
  - loss_scale
  # Profiling
  - straggler
  - gpu_sniff
  - energy_monitor
  - flight_recorder
  - nvtx
  - profiler
  - throughput
  - tflops
```

### S.7 Inclusion Policy Lane

```yaml
training-framework:
  description: |
    Captures PRs from Megatron-LM touching distributed training infrastructure:
    compute kernel fusions, communication overlap, parallelism strategies,
    memory optimization, precision management, and profiling.
  capture_criteria:
    - changed_paths_match:
        - "megatron/core/fusions/**"
        - "megatron/core/tensor_parallel/**"
        - "megatron/core/pipeline_parallel/**"
        - "megatron/core/distributed/**"
        - "megatron/core/optimizer/**"
        - "megatron/core/transformer/moe/**"
        - "megatron/core/ssm/**"
        - "megatron/core/inference/communication/**"
        - "megatron/core/inference/quantization/**"
        - "megatron/core/inference/moe/**"
        - "megatron/core/resharding/**"
        - "megatron/core/nccl_allocator.py"
        - "megatron/core/fp8_utils.py"
        - "megatron/core/fp4_utils.py"
        - "megatron/core/parallel_state.py"
        - "megatron/core/hyper_comm_grid.py"
        - "megatron/core/recompute.py"
        - "megatron/core/energy_monitor.py"
        - "megatron/core/transformer/custom_layers/**"
        - "megatron/training/gpu_sniff_test.py"
        - "**/*.cu"
        - "**/*.cuh"
    - title_contains_any:
        - fp8
        - mxfp8
        - nvfp4
        - fused
        - kernel
        - comm_overlap
        - allreduce
        - reduce_scatter
        - allgather
        - pipeline
        - tensor_parallel
        - context_parallel
        - expert_parallel
        - moe
        - fsdp
        - distributed_optimizer
        - activation_checkpoint
        - recompute
        - nccl
        - nvshmem
        - symmetric
        - multimem
        - nvls
        - straggler
        - profiler
        - energy
        - triton
        - backward
        - wgrad
        - dgrad
  skip_criteria:
    - changed_paths_match_only:
        - "docs/**"
        - "examples/**"
        - "tests/**"
        - "*.md"
        - ".github/**"
        - ".gitlab/**"
        - "docker/**"
        - "images/**"
        - "tools/**"
    - pure_config_only: true
```

### S.8 Schema Extensions (if any)

New optional frontmatter fields for Wiki pages from Megatron-LM:

- `scope: training | inference | both` -- whether the kernel/technique is training-specific, inference-specific, or shared
- `parallelism_dimensions: [tp, pp, dp, cp, ep, sp]` -- which parallelism dimensions the page covers
- `communication_pattern: collective | p2p | multicast | symmetric` -- type of communication
- `sm_utilization: full | partial | zero` -- SM consumption of communication kernels
- `upstream_provider: te | apex | flash_attn | flashinfer | mamba_ssm | native` -- which library provides the actual kernel
- `fp8_recipe: delayed | current | block | mxfp8 | nvfp4` -- which precision recipe applies
- `cuda_graph_compatible: true | false` -- whether the kernel/pattern is CUDA graph safe

### S.9 Hardware Features Relevant to This Library's Training Workloads

| Hardware Feature | Inference Relevance | Training Relevance | Specific Impact on Megatron-LM |
|-----------------|--------------------|--------------------|-------------------------------|
| NVLink 5 (1.8 TB/s) | Partial | Core | Doubles gradient AllReduce/ReduceScatter bandwidth; enables faster TP AllReduce |
| NVSwitch 4 (NVL72, 130 TB/s) | Partial | Core | Enables flat all-to-all for MoE EP dispatch across 72 GPUs |
| NVLink-SHARP FP8 | No | Core | Could reduce gradient AllReduce bandwidth by 4x (not yet integrated for FP8) |
| Symmetric Memory (9x latency) | Core (NVLS inference collectives) | Core | NCCL UB with symmetric registration; NVLS inference collectives already implemented |
| Copy Engine (zero-SM) | Partial | Core | Not yet integrated; would free SMs during AllGather/ReduceScatter |
| MXFP8 hardware (Blackwell) | Core (Triton quantize kernel) | Core | TE MXFP8BlockScaling recipe; custom Triton quantize kernel for inference |
| NVSHMEM | Partial (resharding) | Core | Full resharding pipeline with chunked CUDA kernel |
| NVLink Multimem (ld_reduce/st) | Core (Triton NVLS) | Partial | 27 Triton kernels using inline PTX for inference NVLS collectives |
| HBM3e (192 GB, 8 TB/s) | Core | Core | Larger models per GPU; faster activation recomputation |
| GPU Direct RDMA | Partial | Core | Multi-node gradient sync and PP P2P without CPU copies |

### S.10 Upstream/Downstream Dependencies to Also Track

| Slug | GitHub URL | Relationship | Justification |
|------|-----------|-------------|---------------|
| `transformer-engine` | NVIDIA/TransformerEngine | kernel-provider | Provides FP8 GEMM, LayerNorm, DotProductAttention, FusedAdam; all FP8 recipes delegated to TE |
| `apex` | NVIDIA/apex | kernel-provider (fallback) | Provides fused LayerNorm, scaled masked softmax CUDA, FusedAdam/FusedSGD (fallback when TE unavailable) |
| `flash-attn` | Dao-AILab/flash-attention | kernel-provider | Memory-efficient attention; accessed via TE DotProductAttention backend |
| `flashinfer` | flashinfer-ai/flashinfer | kernel-provider | Fused MoE GEMM, MXFP8 matmul, sampling kernels for inference |
| `nccl` | NVIDIA/nccl | communication-backend | All distributed collectives route through NCCL; NCCL UB and symmetric memory features |
| `mamba-ssm` | state-spaces/mamba | kernel-provider | SSM combined scan+conv1d with training backward; required for Mamba architecture |
| `causal-conv1d` | Dao-AILab/causal-conv1d | kernel-provider | Causal conv1d with CUDA backward for Mamba training |
| `deep-ep` | deepseek-ai/DeepEP | runtime-dependency | MoE expert parallel fused all-to-all dispatch/combine |
| `torchtitan` | pytorch/torchtitan | related-framework | Alternative training framework using PyTorch native FSDP2; complementary approach |
| `torchao` | pytorch/ao | related-framework | Float8 training support for PyTorch native; alternative FP8 path |

---

## Library Type Adaptation Rationale

Megatron-LM is classified as a **full-stack training framework** because:

1. **Dimension 1 (Compute Kernels)**: While Megatron-LM has 82 native Triton kernels, the heavy-compute kernels (GEMM, attention, normalization) come from upstream libraries. However, the native kernels are non-trivial: NVLS communication kernels with inline PTX, fused MoE inference kernels, SSM scan kernels, and MXFP8 quantization. This justifies full Dimension 1 analysis rather than a light pass.

2. **Dimension 2 (Communication)**: Richest dimension -- Megatron-LM implements extensive communication-compute overlap patterns (TP userbuffer, DDP bucket-based, PP async, EP combined 1F1B), NVLS multimem Triton kernels, NCCL user buffer allocator, and NVSHMEM resharding. Full analysis warranted.

3. **Dimension 3 (Parallelism)**: Core strength of Megatron-LM -- 12 parallelism dimensions with orthogonal composition via RankGenerator, HyperCommGrid, Combined 1F1B, Hybrid CP, and multi-module pipeline. Full analysis warranted.

4. **Dimension 4 (Memory)**: Comprehensive -- DistributedOptimizer (ZeRO-style), 6 activation checkpointing strategies, CPU offloading (activations + optimizer states), NCCL allocator, contiguous buffers with bucket partitioning. Full analysis warranted.

5. **Dimension 5 (Precision)**: Rich -- 6 FP8/FP4 scaling strategies via TE delegation, per-module quantization overrides, FP8/FP4 param gather, custom MXFP8 Triton kernel for inference. Full analysis warranted.

6. **Dimension 6 (Profiling)**: Extensive -- Straggler Detector, GPU Sniff Test, Energy Monitor, NCCL Flight Recorder, Chakra traces, NVTX annotations across all pipeline stages. Full analysis warranted.

**No dimensions were skipped or given light treatment.** All six dimensions had substantial findings justifying deep analysis.
