# 开发流程指南

本文档描述从零开始为 NPU 构建软件栈的完整开发流程，按阶段逐步推进。

---

## 阶段 0: 环境准备

### 0.1 硬件环境

```
┌─────────────────────────────────────────────────┐
│  Host (x86_64 Linux)                            │
│  ├── Python 3.10+                               │
│  ├── PyTorch 2.x (CPU 模式)                     │
│  ├── Triton (开发模式)                           │
│  ├── vLLM (可选, 后期集成)                       │
│  └── QEMU SoC (RISC-V, 模拟 NPU + PCIe)  │
│                                                  │
│  NPU SoC (PCIe Device)                          │
│  ├── NPU Core (RV32IMF + RVV + VME)        │
│  ├── PCIe Endpoint                              │
│  └── DDR Controller                             │
└─────────────────────────────────────────────────┘
```

### 0.2 软件依赖

```bash
# 基础环境
sudo apt install python3-pip python3-venv build-essential

# Python 虚拟环境
python3 -m venv ~/npu-env
source ~/npu-env/bin/activate

# PyTorch (CPU 模式, 用于模型定义和算子验证)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Triton (开发模式)
pip install triton --pre --index-url https://download.pytorch.org/whl/nightly/cpu

# vLLM (后期集成)
pip install vllm

# 其他依赖
pip install numpy pyelftools
```

### 0.3 验证 QEMU SoC 可运行

```bash
cd /home/zhaoqing/work/npu
bazel build //tests/verilator_sim:core_mini_axi_sim
bazel build //examples:npu_v2_hello_world_add_floats
# 验证仿真器可运行
```

---

## 阶段 1: PyTorch 自定义算子

### 1.1 核心概念

```python
# torch.library 三步走:
# 1. 定义算子签名
torch.library.define("npu::my_op", "(Tensor a, Tensor b) -> Tensor")
# 2. 提供 CPU fallback (用于调试)
torch.library.impl("npu::my_op", "CPU", cpu_fallback_fn)
# 3. 提供 NPU 实现 (dispatch 到你的后端)
torch.library.impl("npu::my_op", "privateuseone", npu_impl_fn)
```

### 1.2 开发步骤

```
Step 1: 用纯 PyTorch 实现算子逻辑 (CPU fallback)
    ↓
Step 2: 注册到 torch.library
    ↓
Step 3: 实现 NPU dispatch 路径
    ↓
Step 4: 用 torch.compile 验证图捕获
    ↓
Step 5: 对比 CPU 和 NPU 结果
```

### 1.3 完整示例: 自定义 MatMul 算子

```python
# examples/01_pytorch_custom_op/custom_add_op.py
import torch
import torch.library

# Step 1: 定义算子
torch.library.define("npu::matmul", "(Tensor a, Tensor b) -> Tensor")

# Step 2: CPU fallback (调试用)
def matmul_cpu(a, b):
    return torch.matmul(a, b)

torch.library.impl("npu::matmul", "CPU", matmul_cpu)

# Step 3: NPU 实现 (调用你的后端)
def matmul_npu(a, b):
    # 这里会 dispatch 到 NPU Runtime
    from npu_runtime import NPUExecutor
    return NPUExecutor.matmul(a, b)

torch.library.impl("npu::matmul", "npu", matmul_npu)

# Step 4: 使用
model = torch.nn.Sequential(
    torch.nn.Linear(128, 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 128),
)
# 将模型放到 NPU 上
for param in model.parameters():
    param.data = param.data.to("npu")

# 编译并运行
compiled = torch.compile(model, backend="npu")
output = compiled(torch.randn(1, 128))
```

---

## 阶段 2: Triton Kernel 开发

### 2.1 Triton Kernel 基础

```python
# Triton Kernel 编写模式
import triton
import triton.language as tl

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # 程序 ID
    pid = tl.program_id(0)
    # 块坐标
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # 块偏移
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # 加载 A, B 块
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # accumulator
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # 存储结果
    c = accumulator.to(tl.float16)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=offs_m[:, None] < M and offs_n[None, :] < N)
```

### 2.2 NPU Triton Backend

```
Triton Kernel (Python DSL)
    ↓ Triton Frontend
Triton IR (MLIR)
    ↓ NPU Backend (你的代码)
    ├── 向量化: tl.load → vle32.v (向量 load)
    ├── 计算: tl.dot → vfmacc.vv (向量 FMA) 或 zvt.macc (矩阵乘)
    ├── 归约: tl.sum → vfredsum.vs (向量归约)
    └── 存储: tl.store → vse32.v (向量 store)
    ↓
RISC-V RVV 指令序列
    ↓ 汇编/链接
NPU ELF 可执行文件
```

### 2.3 开发步骤

```
Step 1: 编写 Triton Kernel (先用 GPU 后端验证逻辑)
    ↓
Step 2: 实现 NPU Triton Backend
│   ├── 注册后端: triton.register_backend("npu", NPUTritonBackend)
│   ├── 实现 IR 翻译: Triton IR → RISC-V 指令
│   └── 实现代码生成: 生成 .s 文件 → 编译为 ELF
    ↓
Step 3: 集成 PyTorch Dispatch
│   ├── PyTorch Op → Triton Kernel 调用
│   └── Triton Kernel → NPU Backend → ELF
    ↓
Step 4: 在 NPU 仿真器上验证
    └── 对比 GPU 结果 vs NPU 结果
```

---

## 阶段 3: NPU Runtime 开发 (NVIDIA 风格)

### 3.1 Push Buffer 命令流

```python
# NVIDIA 风格: 线性命令流, 不是离散命令包
# Host 写命令到 push buffer → doorbell → RISC-V 取命令

class NPURuntime:
    def push_command(self, cmd: NPUCommand):
        # 1. 写入命令到 push buffer (put_ptr 前进)
        self._write_lpddr(self.put_ptr, cmd.pack())
        self.put_ptr += NPUCommand.SIZE
        # 2. 写 doorbell → 通知 RISC-V 前端
        self._pcie.write_bar0(0x10, self.put_ptr)  # DOORBELL
```

### 3.2 Semaphore 同步机制

```
Semaphore (LPDDR, 4KB):
┌─────────────────────────────────────────────────────────────┐
│  sem[0]: u32  (Compute Engine 完成时写)                     │
│  sem[1]: u32  (Copy Engine 完成时写)                        │
│  sem[2]: u32  (Mgmt Engine 完成时写)                       │
│  ...                                                        │
│  Host 轮询 sem_addr → 值变化 → 完成                        │
└─────────────────────────────────────────────────────────────┘

Doorbell (BAR0 + 0x10):
  写 put_ptr → 通知 RISC-V 前端取命令
```

### 3.3 NPU 执行流程

```python
class NPURuntime:
    def gemm(self, a, b):
        # 1. DMA: A, B → LPDDR data
        a_addr = self._copy_to_lpddr(a)
        b_addr = self._copy_to_lpddr(b)
        # 2. 分配 semaphore
        sem = self.alloc_semaphore()
        # 3. 写 OP_GEMM 命令到 push buffer
        cmd = NPUCommand(op=OP_GEMM, engine=ENGINE_COMPUTE)
        self.push_command(cmd)
        # 4. 等待 semaphore (RISC-V → CP → Compute Engine → sem)
        self.wait_semaphore(sem)
        # 5. DMA: C → Host
        return self._copy_from_lpddr(c_addr, (m, n), dtype)
```

---

## 阶段 4: vLLM 集成

### 4.1 vLLM 架构适配

```
vLLM 原始架构 (GPU):
  Engine → Scheduler → ModelRunner → Worker → torch.nn.Module → CUDA

NPU 适配架构:
  Engine → Scheduler → ModelRunner → NPUWorker → torch.nn.Module
                                                              ↓
                                                    npu::matmul (dispatch)
                                                              ↓
                                                    NPUExecutor → PCIe → NPU
```

### 4.2 关键集成点

```python
# 1. 自定义 Worker
class NPUWorker(vllm.Worker):
    def __init__(self, ...):
        self.npu = NPUExecutor()  # 初始化 NPU
        self.model = load_deepseek_model(...)

    def execute_model(self, model_input):
        # model_input: dict with input_ids, positions, etc.
        # 所有 tensor 的 device = "npu"
        return self.model(model_input)

# 2. 自定义 ModelRunner
class NPUModelRunner(vllm.ModelRunner):
    def __init__(self, ...):
        self.worker = NPUWorker(...)

    def execute_model(self, ...):
        return self.worker.execute_model(...)

# 3. 自定义 Attention (PagedAttention → NPU)
class NPUSdpaAttention(vllm.SdpaAttention):
    def forward(self, ...):
        # 使用 Triton Flash Attention kernel
        return flash_attention_npu(query, key, value, ...)
```

---

## 阶段 5: DeepSeek 模型适配

### 5.1 DeepSeek 模型结构

```
DeepSeek-V2/V3 结构:
┌─────────────────────────────────────────────────────┐
│  Embedding (Vocab × Hidden)                         │
│  ├── token_ids → embedding_table[token_ids]         │
│  └── + position embeddings                          │
├─────────────────────────────────────────────────────┤
│  Transformer Layers (×N)                            │
│  ├── Self-Attention                                 │
│  │   ├── QKV Projection (GEMM) ←── NPU Matrix     │
│  │   ├── Multi-Head Attention (Flash Attn)          │
│  │   │   ├── Q × K^T (GEMM) ←── NPU Matrix       │
│  │   │   ├── Softmax                                │
│  │   │   └ × V (GEMM) ←── NPU Matrix             │
│  │   ├── O Projection (GEMM) ←── NPU Matrix       │
│  │   └── Residual Add                               │
│  ├── MLP (DeepSeek MoE)                              │
│  │   ├── Router (GEMM) → top-k experts             │
│  │   ├── Expert FFN: Gate+Up (GEMM) ←── NPU Matrix │
│  │   ├── SiLU + Mul                                 │
│  │   └── Down (GEMM) ←── NPU Matrix               │
│  └── Residual Add                                   │
├─────────────────────────────────────────────────────┤
│  LM Head (GEMM) ←── NPU Matrix                     │
│  └── logits → softmax → token distribution          │
└─────────────────────────────────────────────────────┘
```

### 5.2 需要适配的算子

| 算子 | PyTorch | Triton Kernel | NPU 指令 | 优先级 |
|------|---------|---------------|---------|--------|
| GEMM | `torch.matmul` | `matmul_kernel` | `zvt.macc` (VME) | P0 |
| Flash Attention | `torch.nn.functional.scaled_dot_product_attention` | `flash_attn_kernel` | RVV 向量化 | P0 |
| RMSNorm | `torch.nn.functional.rms_norm` | `rms_norm_kernel` | RVV 向量化 | P1 |
| Softmax | `torch.softmax` | `softmax_kernel` | RVV 向量化 | P1 |
| SiLU+Mul (Swish) | `F.silu(x) * y` | `silu_mul_kernel` | RVV 向量化 | P1 |
| Embedding | `F.embedding` | `embedding_kernel` | 标量 gather | P2 |
| Top-k (MoE) | `torch.topk` | `topk_kernel` | 标量 | P2 |

### 5.3 权重管理策略

```
Host DDR:                          NPU DDR:
┌─────────────────────┐            ┌─────────────────────┐
│  模型权重 (全部)    │            │  活跃层权重         │
│  ├── Embedding     │  DMA →    │  ├── QKV proj      │
│  ├── Layer 0       │            │  ├── Attention     │
│  ├── Layer 1       │            │  ├── MLP           │
│  ├── ...           │            │  └── ...           │
│  └── LM Head       │            │                     │
└─────────────────────┘            └─────────────────────┘
                                   ↑ 每层推理时按需搬运
```

---

## 开发里程碑

| 里程碑 | 目标 | 验证方式 | 预计周期 |
|--------|------|---------|---------|
| M0 | 环境搭建 + 仿真器验证 | `bazel build` 通过 | 1 周 |
| M1 | PyTorch 自定义算子 (CPU fallback) | `torch.compile` 正确 dispatch | 2 周 |
| M2 | Triton Kernel (GPU 验证) | Triton 编译通过, 结果正确 | 3 周 |
| M3 | NPU Triton Backend | NPU 仿真器上运行通过 | 4 周 |
| M4 | PCIe Runtime (仿真模式) | 端到端 DMA + 执行 | 3 周 |
| M5 | vLLM 集成 (仿真模式) | DeepSeek 推理输出正确 | 4 周 |
| M6 | 硬件验证 (真实 PCIe) | 硬件上推理通过 | 4 周 |
| M7 | 性能优化 | 达到吞吐量目标 | 持续 |
