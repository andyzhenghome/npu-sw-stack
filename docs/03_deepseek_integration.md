# DeepSeek 模型集成指南

本文档描述如何将 DeepSeek 模型适配到 CoralNPU 软件栈上。

---

## 1. DeepSeek 模型架构

### 1.1 模型结构

```
DeepSeek-V2/V3:

┌──────────────────────────────────────────────────────────────────┐
│  Embedding                                                        │
│  ├── vocab_size: 102400                                          │
│  └── hidden_size: 4096                                            │
├──────────────────────────────────────────────────────────────────┤
│  Transformer Layers (×61 for V2, ×61 for V3)                     │
│  ├── Self-Attention                                              │
│  │   ├── QKV Projection: [4096, 12288] GEMM ←── NPU VME        │
│  │   ├── Multi-Head Attention: 128 heads, head_dim=128           │
│  │   │   ├── Q×K^T: [128, seq, 128] GEMM ←── NPU VME          │
│  │   │   ├── Softmax (online)                                   │
│  │   │   └ ×V: [128, seq, 128] GEMM ←── NPU VME              │
│  │   ├── O Projection: [4096, 4096] GEMM ←── NPU VME           │
│  │   └── Residual Add                                           │
│  ├── DeepSeek MoE (Mixture of Experts)                           │
│  │   ├── Router: [4096, 160] GEMM → top-6 experts               │
│  │   ├── Expert FFN (×160 experts):                             │
│  │   │   ├── Gate: [4096, 14080] GEMM ←── NPU VME             │
│  │   │   ├── Up: [4096, 14080] GEMM ←── NPU VME               │
│  │   │   ├── SiLU + Mul                                         │
│  │   │   └── Down: [14080, 4096] GEMM ←── NPU VME             │
│  │   └── Weighted Sum (top-6)                                    │
│  └── Residual Add                                               │
├──────────────────────────────────────────────────────────────────┤
│  LM Head: [4096, 102400] GEMM ←── NPU VME                       │
│  └── logits → softmax → token distribution                      │
└──────────────────────────────────────────────────────────────────┘
```

### 1.2 DeepSeek 特殊之处

| 特性 | DeepSeek-V2 | DeepSeek-V3 | CoralNPU 适配 |
|------|-------------|-------------|---------------|
| MLA (Multi-head Latent Attention) | ✓ | ✓ | QKV 低秩投影, 减少 KV Cache |
| DeepSeek MoE | 160 experts, top-6 | 256 experts, top-8 | 动态路由, 按需搬运 expert 权重 |
| MTP (Multi-Token Prediction) | ✗ | ✓ | 一次生成多 token |
| 量化 | FP8 | FP8 | CoralNPU VME 支持 INT8/FP32/BF16 |

---

## 2. 算子映射

### 2.1 核心算子 → NPU 指令

| 算子 | PyTorch | Triton Kernel | CoralNPU 指令 | VME/Vector |
|------|---------|---------------|--------------|------------|
| GEMM (QKV) | `torch.matmul` | `matmul_kernel` | `zvt.macc` | VME Matrix |
| GEMM (Attn) | `torch.matmul` | `flash_attn_kernel` | `zvt.macc` | VME Matrix |
| GEMM (MLP) | `torch.matmul` | `matmul_kernel` | `zvt.macc` | VME Matrix |
| RMSNorm | `F.rms_norm` | `rms_norm_kernel` | `vfredsum` + `vfmul` | Vector |
| Softmax | `F.softmax` | `softmax_kernel` | `vfredmax` + `vfredsum` | Vector |
| SiLU+Mul | `F.silu(x)*y` | `silu_mul_kernel` | 标量 + `vfmul` | Vector |
| Embedding | `F.embedding` | `embedding_kernel` | 标量 gather | Scalar |
| Router | `torch.matmul` | `router_kernel` | `zvt.macc` | VME Matrix |
| Top-k | `torch.topk` | `topk_kernel` | 标量 | Scalar |

### 2.2 MLA (Multi-head Latent Attention) 适配

```
标准 Attention:
  KV = [num_heads, seq, head_dim]  → KV Cache 很大

MLA (DeepSeek):
  KV_compressed = [seq, latent_dim]  → KV Cache 小 (latent_dim << num_heads*head_dim)
  K = W_UK @ KV_compressed           → 上投影 (GEMM)
  V = W_UV @ KV_compressed           → 上投影 (GEMM)

CoralNPU 适配:
  1. KV Cache 存储压缩后的 latent (小)
  2. 推理时通过 GEMM 上投影还原 K, V
  3. 节省 DTCM/DDR 带宽
```

---

## 3. 权重管理策略

### 3.1 权重分层存储

```
Host DDR:                           NPU DDR (64MB):
┌─────────────────────┐            ┌─────────────────────┐
│  全部模型权重       │            │  当前层权重         │
│  ├── Embedding     │  DMA →    │  ├── QKV proj      │
│  ├── Layer 0       │            │  ├── Attention     │
│  ├── Layer 1       │            │  ├── MLP           │
│  ├── ...           │            │  └── ...           │
│  └── LM Head       │            │                     │
│  (~14GB FP16)      │            │  (~50MB per layer)  │
└─────────────────────┘            └─────────────────────┘
                                   ↑ 每层推理时按需搬运
```

### 3.2 MoE 权重管理

```
MoE 权重 (DeepSeek-V2, 160 experts):
  每个 expert: [4096, 14080] × 2 (gate+up) + [14080, 4096] (down)
  = ~460MB per expert (FP16)
  160 experts = ~73GB → 不可能全部放入 NPU DDR

策略:
  1. Router 先计算 top-6 experts
  2. 只 DMA 当前需要的 6 个 expert 权重到 NPU DDR
  3. 执行 expert FFN
  4. DMA 下一组 expert 权重
  5. 加权求和

时间线:
  t0: Router GEMM → top-6 indices
  t1: DMA expert[3] weights
  t2: DMA expert[7] weights
  ...
  t7: DMA expert[42] weights
  t8-t13: Execute 6 experts (并行或串行)
  t14: Weighted sum → output
```

---

## 4. 内存预算

### 4.1 推理时内存需求 (DeepSeek-V2, seq=4096)

| 组件 | 大小 | 存储位置 |
|------|------|---------|
| 模型权重 (全部) | ~14 GB | Host DDR |
| 当前层权重 | ~50 MB | NPU DDR |
| KV Cache (MLA) | ~200 MB | NPU DDR |
| 激活缓冲区 | ~10 MB | NPU DTCM |
| 中间结果 | ~5 MB | NPU DTCM |
| **NPU 总需求** | **~265 MB** | DDR + DTCM |

### 4.2 CoralNPU 内存配置建议

| 配置 | ITCM | DTCM | DDR | 适用场景 |
|------|------|------|-----|---------|
| 最小 | 8 KB | 32 KB | 64 MB | tiny 模型测试 |
| 小 | 64 KB | 256 KB | 64 MB | small 模型 |
| 中 | 128 KB | 512 KB | 256 MB | 中型模型 |
| 大 | 1 MB | 1 MB | 512 MB | 完整 DeepSeek |

---

## 5. 推理流程优化

### 5.1 Prefill vs Decode

```
Prefill (处理 prompt, 长序列):
  ┌──────────────────────────────────────────────────────┐
  │  input_ids: [1, 4096] (整个 prompt)                  │
  │  → Embedding [4096, 4096]                            │
  │  → Layer 0: Attention [4096, 4096] (全并行)         │
  │  → Layer 0: MLP [4096, 4096]                        │
  │  → ...                                                │
  │  → logits [4096, vocab] → first token                │
  │                                                       │
  │  特点: 计算密集, GEMM 大, 利用 VME 矩阵引擎          │
  └──────────────────────────────────────────────────────┘

Decode (逐 token 生成):
  ┌──────────────────────────────────────────────────────┐
  │  input_ids: [1, 1] (单个 token)                      │
  │  → Embedding [1, 4096]                              │
  │  → Layer 0: Attention [1, 4096] + KV Cache 读取     │
  │  → Layer 0: MLP [1, 4096]                           │
  │  → ...                                                │
  │  → logits [1, vocab] → next token                    │
  │                                                       │
  │  特点: 内存带宽密集, KV Cache 读取, 适合 DMA 优化    │
  └──────────────────────────────────────────────────────┘
```

### 5.2 Continuous Batching

```
Step 0: [seq0: tokens 1-5]  [seq1: tokens 1-3]
Step 1: [seq0: token 6]     [seq1: token 4]
Step 2: [seq0: token 7]     [seq1: DONE]     [seq2: tokens 1-2]
Step 3: [seq0: token 8]     [seq2: token 3]
...

vLLM Scheduler 自动管理 batch:
  - 新请求加入 batch
  - 完成的请求移出 batch
  - 最大化 NPU 利用率
```

---

## 6. 性能优化建议

### 6.1 VME 矩阵引擎优化

```
1. GEMM 分块大小匹配 VME tile:
   - VME tile: 128×128 (推荐)
   - BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 128

2. 避免 VME tile 边界浪费:
   - 当 M 或 N 不是 128 的倍数时, 用 mask 处理边界

3. GEMM 融合:
   - QKV 投影: 3 个 GEMM 融合为 1 个 (输出 [M, 3H])
   - Gate+Up: 2 个 GEMM 融合为 1 个 (输出 [M, 2I])
```

### 6.2 内存优化

```
1. 权重预取:
   - 在当前层计算时, DMA 下一层权重 (流水线)

2. KV Cache 分页:
   - vLLM PagedAttention → NPU DTCM 页管理
   - 按需分配, 避免碎片化

3. 激活内存复用:
   - QKV 拆分后, q/k/v buffer 可复用
   - Attention 输出后, Q/K/V buffer 可释放
```

### 6.3 PCIe 带宽优化

```
1. 批量 DMA:
   - 合并多个小 DMA 为一个大批次
   - 减少 doorbell 触发次数

2. DMA 流水线:
   - DMA 权重 ‖ 计算当前层
   - 隐藏 DMA 延迟

3. 零拷贝:
   - PyTorch Tensor 直接映射到 DMA buffer
   - 避免 Host 侧额外拷贝
```
