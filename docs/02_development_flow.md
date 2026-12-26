# 开发流程指南

本文档描述从零开始为 CoralNPU 构建软件栈的完整开发流程，按阶段逐步推进。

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
│  └── CoralNPU 仿真器 (Verilator)                 │
│                                                  │
│  NPU SoC (PCIe Device)                          │
│  ├── CoralNPU Core (RV32IMF + RVV + VME)        │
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

### 0.3 验证 CoralNPU 仿真器

```bash
cd /home/zhaoqing/work/coralnpu
bazel build //tests/verilator_sim:core_mini_axi_sim
bazel build //examples:coralnpu_v2_hello_world_add_floats
# 验证仿真器可运行
```

---

## 阶段 1: PyTorch 自定义算子

### 1.1 核心概念

```python
# torch.library 三步走:
# 1. 定义算子签名
torch.library.define("coralnpu::my_op", "Tensor(Tensor, Tensor) -> Tensor")
# 2. 提供 CPU fallback (用于调试)
torch.library.impl("coralnpu::my_op", "CPU", cpu_fallback_fn)
# 3. 提供 NPU 实现 (dispatch 到你的后端)
torch.library.impl("coralnpu::my_op", "coralnpu", npu_impl_fn)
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
torch.library.define("coralnpu::matmul", "Tensor(Tensor, Tensor) -> Tensor")

# Step 2: CPU fallback (调试用)
def matmul_cpu(a, b):
    return torch.matmul(a, b)

torch.library.impl("coralnpu::matmul", "CPU", matmul_cpu)

# Step 3: NPU 实现 (调用你的后端)
def matmul_npu(a, b):
    # 这里会 dispatch 到 CoralNPU Runtime
    from npu_runtime import NPUExecutor
    return NPUExecutor.matmul(a, b)

torch.library.impl("coralnpu::matmul", "coralnpu", matmul_npu)

# Step 4: 使用
model = torch.nn.Sequential(
    torch.nn.Linear(128, 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 128),
)
# 将模型放到 NPU 上
for param in model.parameters():
    param.data = param.data.to("coralnpu")

# 编译并运行
compiled = torch.compile(model, backend="coralnpu")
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

### 2.2 CoralNPU Triton Backend

```
Triton Kernel (Python DSL)
    ↓ Triton Frontend
Triton IR (MLIR)
    ↓ CoralNPU Backend (你的代码)
    ├── 向量化: tl.load → vle32.v (向量 load)
    ├── 计算: tl.dot → vfmacc.vv (向量 FMA) 或 zvt.macc (矩阵乘)
    ├── 归约: tl.sum → vfredsum.vs (向量归约)
    └── 存储: tl.store → vse32.v (向量 store)
    ↓
RISC-V RVV 指令序列
    ↓ 汇编/链接
CoralNPU ELF 可执行文件
```

### 2.3 开发步骤

```
Step 1: 编写 Triton Kernel (先用 GPU 后端验证逻辑)
    ↓
Step 2: 实现 CoralNPU Triton Backend
│   ├── 注册后端: triton.register_backend("coralnpu", CoralNPUTritonBackend)
│   ├── 实现 IR 翻译: Triton IR → RISC-V 指令
│   └── 实现代码生成: 生成 .s 文件 → 编译为 ELF
    ↓
Step 3: 集成 PyTorch Dispatch
│   ├── PyTorch Op → Triton Kernel 调用
│   └── Triton Kernel → CoralNPU Backend → ELF
    ↓
Step 4: 在 CoralNPU 仿真器上验证
    └── 对比 GPU 结果 vs NPU 结果
```

---

## 阶段 3: PCIe Runtime 开发

### 3.1 PCIe 设备发现

```python
# PCIe 设备通过 /sys/bus/pci/devices/ 发现
# VENDOR_ID=0xXXXX, DEVICE_ID=0xXXXX

import mmap
import os
import struct

class PCIeDevice:
    def __init__(self, bdf="0000:01:00.0"):
        self.bdf = bdf
        self.sysfs_path = f"/sys/bus/pci/devices/{bdf}"
        self.bars = {}  # BAR index → mmap 对象

        # 启用 PCIe device
        with open(f"{self.sysfs_path}/config", "rb") as f:
            config = f.read(256)
            # 读取 BAR0 地址
            bar0_addr = struct.unpack_from("<I", config, 0x10)[0]

        # 映射 BAR (需要 UIO 驱动或 vfio-pci)
        bar0_fd = os.open(f"/dev/uio0", os.O_RDWR)
        self.bars[0] = mmap.mmap(bar0_fd, 4096, offset=0)
```

### 3.2 DMA 编程模式

```
DMA 描述符环 ( BAR2, 4KB ):
┌─────────────────────────────────────────────────────────────┐
│  Descriptor[0]                                              │
│  ├── src_addr: Host DDR 物理地址 (0x7f00_0000)            │
│  ├── dst_addr: NPU DTCM 地址 (0x1000_0000)               │
│  ├── length:    4096 bytes                               │
│  ├── flags:     DMA_H2D (Host to Device)                 │
│  └── next:      &Descriptor[1]                           │
│                                                             │
│  Descriptor[1]                                              │
│  ├── src_addr: NPU DTCM 地址                              │
│  ├── dst_addr: Host DDR 物理地址                          │
│  ├── length:    4096 bytes                               │
│  ├── flags:     DMA_D2H (Device to Host)                 │
│  └── next:      NULL (链尾)                               │
└─────────────────────────────────────────────────────────────┘

Doorbell 寄存器 ( BAR0 + 0x20):
  写入 descriptor 地址 → 触发 DMA 链执行
```

### 3.3 NPU 执行流程

```python
class NPUExecutor:
    def execute_kernel(self, kernel_elf, input_tensors, output_tensors):
        # 1. DMA: 输入数据 → NPU DTCM
        self.dma.h2d(input_tensors, npu_dtcm_addr)

        # 2. 加载 kernel 到 ITCM
        self.load_program(kernel_elf, npu_itcm_addr)

        # 3. 设置 PC start
        self.write_csr(PC_START, npu_itcm_addr)

        # 4. 释放 reset
        self.write_csr(RESET_CONTROL, 0)

        # 5. 等待完成 (轮询 STATUS)
        while not self.read_csr(STATUS) & HALTED:
            pass

        # 6. DMA: 结果 → Host
        self.dma.d2h(output_tensors, npu_dtcm_addr)
```

---

## 阶段 4: vLLM 集成

### 4.1 vLLM 架构适配

```
vLLM 原始架构 (GPU):
  Engine → Scheduler → ModelRunner → Worker → torch.nn.Module → CUDA

CoralNPU 适配架构:
  Engine → Scheduler → ModelRunner → CoralNPUWorker → torch.nn.Module
                                                              ↓
                                                    coralnpu::matmul (dispatch)
                                                              ↓
                                                    NPUExecutor → PCIe → CoralNPU
```

### 4.2 关键集成点

```python
# 1. 自定义 Worker
class CoralNPUWorker(vllm.Worker):
    def __init__(self, ...):
        self.npu = NPUExecutor()  # 初始化 NPU
        self.model = load_deepseek_model(...)

    def execute_model(self, model_input):
        # model_input: dict with input_ids, positions, etc.
        # 所有 tensor 的 device = "coralnpu"
        return self.model(model_input)

# 2. 自定义 ModelRunner
class CoralNPUModelRunner(vllm.ModelRunner):
    def __init__(self, ...):
        self.worker = CoralNPUWorker(...)

    def execute_model(self, ...):
        return self.worker.execute_model(...)

# 3. 自定义 Attention (PagedAttention → NPU)
class CoralNPUSdpaAttention(vllm.SdpaAttention):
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
| M3 | CoralNPU Triton Backend | NPU 仿真器上运行通过 | 4 周 |
| M4 | PCIe Runtime (仿真模式) | 端到端 DMA + 执行 | 3 周 |
| M5 | vLLM 集成 (仿真模式) | DeepSeek 推理输出正确 | 4 周 |
| M6 | 硬件验证 (真实 PCIe) | 硬件上推理通过 | 4 周 |
| M7 | 性能优化 | 达到吞吐量目标 | 持续 |
