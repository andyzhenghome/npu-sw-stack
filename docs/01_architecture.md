# NPU 软件栈架构详解

本文档详细描述基于 PyTorch + Triton + vLLM 为 CoralNPU 构建软件栈的完整架构。

---

## 1. 整体架构分层

```
用户请求 (HTTP/gRPC)
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│  vLLM 推理框架                                                    │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────┐ │
│  │ Engine   │→│ Scheduler   │→│ ModelRunner  │→│ Worker   │ │
│  │ (HTTP)   │  │ (Batching)  │  │ (Forward)   │  │ (Exec)   │ │
│  └──────────┘  └──────────────┘  └──────────────┘  └──────────┘ │
├──────────────────────────────────────────────────────────────────┤
│  PyTorch 框架                                                    │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────┐ │
│  │ Model    │→│ Dynamo FX   │→│ torch.compile│→│ Dispatch │ │
│  │ (权重)   │  │ (图捕获)    │  │ (优化)       │  │ (算子)   │ │
│  └──────────┘  └──────────────┘  └──────────────┘  └──────────┘ │
├──────────────────────────────────────────────────────────────────┤
│  Triton 编译器                                                    │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────┐ │
│  │ Triton   │→│ Triton IR   │→│ Custom      │→│ RISC-V   │ │
│  │ DSL      │  │ (中间表示)  │  │ Backend     │  │ Machine │ │
│  │ (Kernel) │  │             │  │ (适配器)     │  │ Code    │ │
│  └──────────┘  └──────────────┘  └──────────────┘  └──────────┘ │
├──────────────────────────────────────────────────────────────────┤
│  CoralNPU Runtime (自研)                                          │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────┐ │
│  │ PCIe     │→│ Memory      │→│ Command     │→│ NPU      │ │
│  │ Driver   │  │ Manager     │  │ Queue       │  │ Device   │ │
│  │ (mmap)   │  │ (DMA)       │  │ (Launch)    │  │ (执行)   │ │
│  └──────────┘  └──────────────┘  └──────────────┘  └──────────┘ │
├──────────────────────────────────────────────────────────────────┤
│  CoralNPU 硬件 (PCIe SoC)                                       │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │  PCIe Endpoint                                             │ │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌──────────────┐  │ │
│  │  │ BAR0    │  │ BAR1    │  │ BAR2    │  │ BAR3         │  │ │
│  │  │ CSR     │  │ DTCM   │  │ DMA     │  │ External    │  │ │
│  │  │ Regs    │  │ MMIO   │  │ Ring    │  │ Memory      │  │ │
│  │  └─────────┘  └─────────┘  └─────────┘  └──────────────┘  │ │
│  │                                                              │ │
│  │  ┌──────────────────────────────────────────────────────┐   │ │
│  │  │  RISC-V Core (RV32IMF + RVV 1.0 + VME Matrix)     │   │ │
│  │  │  ┌────────┐  ┌──────────┐  ┌────────────────────┐  │   │ │
│  │  │  │Scalar  │  │Vector   │  │ Matrix Engine      │  │   │ │
│  │  │  │Core    │→│ Engine  │→│ (GEMM, INT8/FP32) │  │   │ │
│  │  │  └────────┘  └──────────┘  └────────────────────┘  │   │ │
│  │  │  ┌────────┐  ┌──────────────────────────────────┐  │   │ │
│  │  │  │ITCM   │  │ DTCM (32KB-1MB) + External DDR    │  │   │ │
│  │  │  │8KB-1MB│  │                                  │  │   │ │
│  │  │  └────────┘  └──────────────────────────────────┘  │   │ │
│  │  └──────────────────────────────────────────────────────┘   │ │
│  └────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────┘
```

---

## 2. 数据流详解

### 2.1 推理请求的完整路径

```
1. 用户发送请求: POST /v1/chat/completions {"model": "deepseek", "messages": [...]}

2. vLLM Engine 接收 → Scheduler 创建 SequenceGroup → 分配 KV Cache

3. ModelRunner.forward():
   ┌─────────────────────────────────────────────────────────────────┐
   │  Embedding: token_ids → embedding_table[token_ids]             │
   │      ↓                                                          │
   │  Transformer Layers (×N):                                       │
   │    ├── RMSNorm                                                  │
   │    ├── QKV Projection (GEMM) ←── Triton Kernel → NPU          │
   │    ├── Flash Attention ←── Triton Kernel → NPU                │
   │    ├── O Projection (GEMM) ←── Triton Kernel → NPU            │
   │    ├── Residual Add                                            │
   │    ├── RMSNorm                                                  │
   │    ├── MLP: Gate+Up (GEMM) ←── Triton Kernel → NPU            │
   │    ├── SiLU + Mul                                               │
   │    └── Down Projection (GEMM) ←── Triton Kernel → NPU          │
   │      ↓                                                          │
   │  LM Head (GEMM) ←── Triton Kernel → NPU                       │
   │      ↓                                                          │
   │  logits → argmax → next_token                                   │
   └─────────────────────────────────────────────────────────────────┘

4. 每个算子在 NPU 上的执行流程:
   PyTorch Op → torch.compile → Triton Kernel → Triton Backend
   → RISC-V RVV 指令序列 → PCIe DMA → CoralNPU 执行
   → DMA 回传结果 → Host 内存 → PyTorch Tensor
```

### 2.2 PCIe 数据传输流程

```
Host (x86)                              NPU SoC (PCIe Device)
   │                                         │
   │  1. mmap BAR0 (CSR)                     │
   │  ─────────────────────────────────→     │  BAR0: 控制寄存器
   │  2. mmap BAR1 (DTCM)                    │
   │  ─────────────────────────────────→     │  BAR1: 本地数据存储
   │  3. mmap BAR2 (DMA Ring)                │
   │  ─────────────────────────────────→     │  BAR2: DMA 描述符环
   │                                         │
   │  4. 写入 DMA 描述符 (源地址, 长度)      │
   │  ─────────────────────────────────→     │
   │  5. 写 doorbell寄存器触发DMA            │
   │  ─────────────────────────────────→     │
   │                                         │──→ DMA Engine 搬运数据
   │                                         │     Host Mem → NPU DTCM
   │  6. 写 NPU 命令 (PC_start, release)     │
   │  ─────────────────────────────────→     │
   │                                         │──→ NPU Core 执行
   │                                         │     (RVV + VME 矩阵)
   │  7. 轮询 STATUS 寄存器                  │
   │  ←───────────────────────────────────   │  HALTED=1 表示完成
   │  8. 读取结果 (BAR1 或 DMA 回传)         │
   │  ←───────────────────────────────────   │
   │                                         │
```

---

## 3. 各层详细说明

### 3.1 PyTorch 层

**职责**: 模型定义、算子调度、torch.compile 图优化

**关键机制**:
- `torch.library`: 注册自定义算子，让 PyTorch 知道如何 dispatch 到你的后端
- `torch.compile`: 将模型编译为优化后的算子图 (FX Graph)
- `torch.ops`: 算子命名空间，自定义算子注册在这里
- `torch.Tensor`: 数据载体，device 属性标记在哪个设备上

**CoralNPU 集成点**:
```python
# 注册自定义算子
torch.library.define("coralnpu::matmul", "Tensor(Tensor, Tensor) -> Tensor")

# 注册算子实现 (fallback 到 CPU)
torch.library.impl("coralnpu::matmul", "CPU", lambda A, B: ...)

# 注册 NPU 算子实现 (dispatch 到你的后端)
torch.library.impl("coralnpu::matmul", "coralnpu", lambda A, B: ...)
```

### 3.2 Triton 层

**职责**: 算子内核编译，将高层算子编译为硬件指令

**Triton 架构**:
```
Triton DSL (Python)
    ↓
Triton Frontend (Python → MLIR)
    ↓
Triton IR (中间表示)
    ↓
Triton Backend (可插拔)
    ├── CUDA Backend (默认)
    ├── CPU Backend
    └── CoralNPU Backend (自研)
        ↓
    RISC-V RVV 指令序列
        ↓
    CoralNPU 可执行二进制
```

**Triton Backend 接口**:
```python
# Triton 后端需要实现以下接口:
class CoralNPUTritonBackend(TritonBackend):
    def hash(self) -> str: ...           # 后端标识
    def supports(self, op, ...) -> bool: ...  # 算子支持检查
    def make_ir(self, ...): ...           # IR 生成
    def codegen(self, ...): ...          # 代码生成
```

### 3.3 PCIe Runtime 层

**职责**: Host 与 NPU SoC 之间的通信

**关键组件**:
- `PCIeDevice`: PCIe 设备发现与 BAR 映射
- `NPUMemory`: NPU 内存管理 (DTCM, DDR, DMA buffer)
- `NPUCommandQueue`: 命令队列与同步
- `NPUExecutor`: 执行调度

**BAR 映射**:
| BAR | 用途 | 访问方式 |
|-----|------|---------|
| BAR0 | CSR 控制寄存器 | mmap, 4KB |
| BAR1 | DTCM 数据空间 | mmap, 1MB |
| BAR2 | DMA 描述符环 | mmap, 4KB |
| BAR3 | 外部 DDR 窗口 | mmap, 64MB |

### 3.4 vLLM 层

**职责**: 高性能推理服务

**关键组件**:
- `Engine`: HTTP API 入口
- `Scheduler`: 请求调度, continuous batching
- `ModelRunner`: 模型前向传播
- `Worker`: 执行单元, 管理 GPU/NPU 资源
- `PagedAttention`: KV Cache 分页管理

**CoralNPU 集成点**:
```python
class CoralNPUWorker(vllm.Worker):
    def __init__(self, ...):
        self.npu = CoralNPUDevice(...)  # 初始化 NPU

    def execute_model(self, model_input):
        # model_input 包含 input_ids, positions, intermediate_tensors
        # 调用 PyTorch 模型, dispatch 到 NPU
        output = self.model(model_input)
        return output
```

---

## 4. CoralNPU 硬件抽象

### 4.1 指令集支持

| 指令类别 | 支持的指令 | Triton 对应 |
|---------|-----------|-------------|
| 标量整数 | add, sub, mul, and, or, shift | 标量运算 |
| 标量浮点 | fadd, fsub, fmul, fma, fdiv | 标量 FP 运算 |
| RVV 向量 | vadd, vsub, vmul, vfmacc, vfredsum | 向量化运算 |
| VME 矩阵 | zvt.macc (GEMM) | 张量核心运算 |
| 内存 | vle, vse (向量 load/store) | 数据搬运 |
| 控制 | fence, fence.i, ecall | 同步 |

### 4.2 内存层次

```
┌──────────────────────────────────────────────────────┐
│  Host DDR (x86)                                      │
│  ┌──────────────────────────────────────────────┐   │
│  │  PyTorch Tensor, Model Weights, KV Cache    │   │
│  └──────────────────────────────────────────────┘   │
│           │ PCIe DMA (BAR2)                          │
│           ▼                                         │
│  NPU External DDR (BAR3 window)                      │
│  ┌──────────────────────────────────────────────┐   │
│  │  Model Weights (驻留), Intermediate Results │   │
│  └──────────────────────────────────────────────┘   │
│           │ DMA / AXI Master                        │
│           ▼                                         │
│  NPU DTCM (BAR1, 32KB-1MB)                          │
│  ┌──────────────────────────────────────────────┐   │
│  │  Activation Buffers, KV Cache tiles, Scratch│   │
│  └──────────────────────────────────────────────┘   │
│           │ 128-bit DBus (single cycle)             │
│           ▼                                         │
│  NPU Compute Units                                  │
│  ┌──────────────────────────────────────────────┐   │
│  │  Scalar Core + Vector Engine + Matrix Engine│   │
│  └──────────────────────────────────────────────┘   │
│                                                     │
│  NPU ITCM (0x0000_0000, 8KB-1MB)                   │
│  ┌──────────────────────────────────────────────┐   │
│  │  Program Instructions (code)                 │   │
│  └──────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────┘
```

---

## 5. 开发流程图

```
阶段1: 基础环境搭建
├── 安装 PyTorch, Triton, vLLM
├── 验证 CoralNPU 仿真器可运行
└── 建立 PCIe 设备抽象层

阶段2: 算子开发
├── 编写 Triton Kernel (GEMM, Attention)
├── 实现 Triton CoralNPU Backend
│   ├── Triton IR → RISC-V RVV 指令翻译
│   └── 矩阵运算 → VME zvt.macc 指令
├── 通过 PyTorch torch.library 注册算子
└── 在仿真器上验证正确性

阶段3: 运行时开发
├── PCIe BAR 映射与寄存器访问
├── DMA 引擎编程 (Host→NPU, NPU→Host)
├── NPU 命令队列与同步机制
└── 内存管理 (权重驻留, 激活搬运)

阶段4: vLLM 集成
├── 实现 CoralNPUWorker
├── 适配 ModelRunner
├── 集成 PagedAttention
└── 端到端推理测试

阶段5: DeepSeek 模型适配
├── 模型权重加载与量化
├── DeepSeek 架构特殊算子
├── 性能优化 (算子融合, 内存复用)
└── 生产部署
```

---

## 6. 与现有 CoralNPU 代码的关系

```
CoralNPU 仓库 (硬件/仿真)          NPU 软件栈 (本仓库)
├── hw_sim/                        ├── examples/
│   └── coralnpu_v2_sim_pybind     │   ├── 01_pytorch_custom_op/
│       (Python 仿真器绑定)        │   │   └── custom_backend.py → 调用仿真器
│                                  │   ├── 02_triton_kernel/
│                                  │   │   └── coralnpu_backend.py → 生成 RISC-V 代码
│                                  │   ├── 03_pcie_backend/
│                                  │   │   └── pcie_device.py → 硬件 PCIe (仿真时映射到仿真器)
│                                  │   └── 04_vllm_integration/
│                                  │       └── coralnpu_worker.py → vLLM Worker
├── sw/
│   ├── coralnpu_sim/             │
│   │   └── coralnpu_v2_sim_utils.py ← 仿真时替代 PCIe
│   └── opt/
│       └── litert-micro/          ← 参考: LiteRT-Micro 算子实现
└── toolchain/                     ← RISC-V 交叉编译工具链
    └── coralnpu_v2_toolchain      ← 编译 NPU 程序
```

**仿真模式 vs 硬件模式**:
- 仿真模式: PCIe 设备抽象层使用 `coralnpu_v2_sim_pybind` 替代
- 硬件模式: PCIe 设备抽象层使用 `/dev/mem` 或 UIO 驱动映射真实 BAR
