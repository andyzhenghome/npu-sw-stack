# 从零理解 NPU 软件栈：PyTorch + vLLM + Triton 如何为一颗自研芯片工作

> **配套代码仓库**: https://github.com/andyzhenghome/npu-sw-stack
>
> ```bash
> git clone https://github.com/andyzhenghome/npu-sw-stack.git
> cd npu-sw-stack
> python3 tests/test_integration.py    # 验证环境
> ```
>
> 这篇文章写给想入门 NPU（神经网络处理器）软件开发的同学。
> 假设你了解 Python 和一点 C/C++，但对编译器、推理框架、芯片驱动这些概念还是模糊的。
> 读完你应该能回答：**一颗自研 NPU 跑大模型推理，背后的软件到底是怎么串起来的？**

---

## 一、先搞懂一件事：为什么需要"软件栈"

### 1.1 硬件不能直接跑模型

你手里有一颗自研 NPU 芯片，它能执行 RISC-V 指令，有向量引擎和矩阵引擎。但你要跑的是 DeepSeek——一个几十 GB 参数的 Transformer 模型。

问题来了：

```
你的代码：                     NPU 能理解的：
model(input_ids)               zvt.macc vt0, mt0, mt1     ← 矩阵乘加
  ↓                            vle32.v v0, (addr)        ← 向量加载
  embedding(x)                  vse32.v v0, (addr)        ← 向量存储
  matmul(a, b)                  vfredsum.vs v0, v1, v0    ← 向量归约
  attention(q, k, v)            ...几百条汇编指令...
  softmax(x)                    
  ...                           
```

**中间差了十万八千里。** 你需要一层"翻译"——把高层模型代码翻译成 NPU 能执行的指令。这就是软件栈存在的意义。

### 1.2 软件栈是什么

简单说，软件栈就是**一系列层叠在一起的软件，每一层负责翻译一部分工作**：

```
你的应用代码 (跑 DeepSeek)
    ↓ 翻译
推理框架 (vLLM) ——负责"怎么高效跑推理"
    ↓ 翻译
深度学习框架 (PyTorch) ——负责"模型长什么样"
    ↓ 翻译
算子编译器 (Triton) ——负责"怎么把算子编译成芯片指令"
    ↓ 翻译
运行时 (Runtime) ——负责"怎么跟芯片通信"
    ↓
NPU 硬件
```

每一层都向上提供简洁接口，向下调用下一层。你不需要手写汇编，也不需要管 PCIe 寄存器——软件栈替你干了。

---

## 二、三层框架各干什么

### 2.1 PyTorch：定义模型，调度算子

**你写模型的方式：**

```python
class MyModel(nn.Module):
    def forward(self, x):
        x = self.attn(x)      # 注意力
        x = self.mlp(x)       # 前馈网络
        return x
```

PyTorch 做两件事：

1. **记录你写了什么** —— 它跟踪每个算子的调用顺序（matmul → relu → matmul...）
2. **决定在哪里执行** —— 这就是"算子分发"（dispatch）

**关键概念：算子分发**

PyTorch 内置了几百个算子（`torch.matmul`、`torch.softmax`...），每个算子都有一个"分发器"。分发器问："这个 tensor 在哪个设备上？在 CPU 上就用 CPU 实现，在 GPU 上就用 CUDA 实现。"

**我们要做的**：注册一个新的设备类型，让 PyTorch 知道"还有一个叫 NPU 的设备"，并告诉它每个算子在这个设备上怎么执行。

这就是 **privateuse1** 机制：

```python
# 注册自定义后端
torch.utils.rename_privateuse1_backend("npu")

# 注册算子在 privateuseone 设备上的实现
torch.library.impl("npu::matmul", "privateuseone", my_matmul_fn)
```

注册后，`tensor.to("privateuseone")` 就能用，`torch.matmul` 自动走到你的实现。

### 2.2 Triton：算子编译器

**问题**：PyTorch 只知道"我要一个 matmul"，但 NPU 需要的是"先加载 A 的 128×128 块到向量寄存器，再执行 zvt.macc，再存回内存"——怎么翻译？

**Triton 的角色**：它是算子编译器。你用类 Python 的 DSL 写算子内核，Triton 帮你编译成硬件指令。

```python
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, ...):
    # 每个 program 处理一个 128×128 的输出块
    pid = tl.program_id(0)
    # 加载 A 块
    a = tl.load(a_ptr + offsets)
    # 矩阵乘加
    acc += tl.dot(a, b)
    # 存储
    tl.store(c_ptr + offsets, acc)
```

**关键概念：Triton Backend**

Triton 本身不生成硬件指令——它生成一个中间表示（IR），然后交给"后端"翻译。Triton 自带 CUDA 后端（生成 PTX 汇编），但我们要写自己的 **NPU 后端**：

```python
class NPUTritonBackend:
    def codegen(self, ir, kernel_name):
        # Triton IR → RISC-V 汇编
        asm = self._ir_to_asm(ir)
        # 汇编 → ELF（调用 RISC-V 工具链）
        elf = self._asm_to_elf(asm)
        return elf
```

翻译规则很简单：

| Triton DSL | NPU 指令 | 含义 |
|-----------|-------------|------|
| `tl.load(ptr)` | `vle32.v v0, (addr)` | 向量加载 |
| `tl.dot(a, b)` | `zvt.macc vt0, mt0, mt1` | 矩阵乘加（VME 引擎） |
| `tl.store(ptr, val)` | `vse32.v v0, (addr)` | 向量存储 |
| `tl.sum(a)` | `vfredsum.vs v0, v1, v0` | 向量归约求和 |

### 2.3 vLLM：推理服务框架

**问题**：PyTorch 能跑模型，但怎么高效跑？比如：

- 多个用户同时请求，怎么调度？（Continuous Batching）
- KV Cache 怎么管理？（PagedAttention）
- 怎么提供 HTTP API？

**vLLM 的角色**：这些它都替你做了。你只需要告诉它"用哪块硬件"。

**关键概念：Platform Plugin**

vLLM 原本只支持 NVIDIA GPU 和 CPU。它通过"平台"抽象来管理硬件：

```python
class NPUPlatform:
    @staticmethod
    def get_device_name():
        return "npu"       # vLLM 问：这是什么设备？

    @staticmethod
    def get_device_total_memory():
        return 64 * 1024 * 1024  # vLLM 问：有多少内存给 KV Cache？

    def create_worker(self, ...):
        return NPUWorker(...)  # vLLM 问：给我一个执行单元
```

注册后，vLLM 就知道怎么在你的 NPU 上跑推理了。

---

## 三、三层怎么共享一套 Runtime

### 3.1 为什么要共享

三层各自有自己的"胶水代码"，但它们最终都要跟芯片做同样的事：

```
PyTorch 的 matmul 实现：         vLLM 的 Worker：              Triton 的 codegen：
  1. 分配 NPU 内存                 1. 分配 NPU 内存               1. 分配 ITCM 加载 kernel
  2. Host→NPU 拷贝数据             2. Host→NPU 拷贝权重           2. 编译生成 ELF
  3. 启动 NPU 执行                 3. 启动 NPU 执行               3. 加载 ELF 到 ITCM
  4. NPU→Host 拷贝结果             4. NPU→Host 拷贝结果           4. 通过 Runtime 加载
```

如果每层各写一套，会重复劳动，还容易不一致。**正确做法**：写一个 Runtime，三层都调它。

### 3.2 Runtime 的接口

```python
class NPURuntime:
    # 内存 / 数据搬运（Host ↔ LPDDR）
    def alloc_lpddr(self, size): ...                    # LPDDR 数据区分配
    def copy_tensor_to_npu(self, data): ...             # Host → LPDDR
    def copy_tensor_from_npu(self, addr, shape, dtype): ...  # LPDDR → Host

    # kernel 加载（Triton backend 用）
    def load_kernel(self, elf): ...                     # 二进制 → LPDDR

    # 算子（push buffer 命令流 + semaphore 完成通知）
    def gemm(self, a, b): ...                           # Compute Engine
    def memcpy(self, src, dst, length): ...              # Copy Engine
    def mcu_task(self, entry, param): ...                # Management Engine
    def rvv_op(self, kernel, in_ptrs, out_ptrs): ...     # RVV 向量运算
    def push_command(self, cmd): ...                     # 提交 + doorbell
    def wait_semaphore(self, sem): ...                   # 等引擎完成
```

**三层都调同一组接口**，只是调用场景不同：

```
PyTorch 调:  copy_tensor_to_npu → gemm → copy_tensor_from_npu   （算子执行）
vLLM 调:    copy_tensor_to_npu（权重加载）+ 查 get_total_memory（KV cache 规划）
Triton 调:  codegen → load_kernel（编译后的 kernel 加载）
```

### 3.3 单例模式保证共享

```python
class NPURuntime:
    _instance = None

    @classmethod
    def instance(cls, mode="sim"):
        if cls._instance is None:
            cls._instance = cls(mode)
        return cls._instance
```

无论 PyTorch、vLLM 还是 Triton 调 `NPURuntime.instance()`，拿到的都是同一个对象。测试验证了这一点：

```
Test: Three Layers Share One Runtime
  PASSED: all same instance    ← 三层拿到同一个 Runtime
```

---

## 四、一个完整请求的旅程

让我们跟着一个请求走一遍全流程：

```
用户: POST /v1/chat/completions {"prompt": "Hello"}
```

**Step 1: vLLM 接收**

```
vLLM Engine 收到请求
  └→ 查 Platform Plugin: "NPUPlatform"
      └→ 创建 NPUWorker
          └→ Worker.execute_model(input_ids)
```

**Step 2: PyTorch 前向传播**

```
model(input_ids)
  └→ embedding: token → vector
      └→ Layer 0:
          ├→ RMSNorm          → torch.ops.npu.rms_norm
          │   └→ Runtime (共享) ← 三层同一个实例
          │   └→ SoC 上由 RVV 引擎执行
          ├→ QKV Projection   → torch.ops.npu.matmul
          │   └→ Runtime.copy_tensor_to_npu()  → LPDDR
          │   └→ Runtime.gemm()  → push buffer + semaphore
          ├→ Flash Attention  → torch.ops.npu.flash_attn
          │   └→ Runtime.copy_tensor_to_npu()
          │   └→ Runtime.gemm()（Q×Kᵀ、softmax、×V）
          └→ Residual Add
```

**Step 3: Triton 编译（首次运行时）**

```
torch.ops.npu.matmul 被调用
  └→ Triton Kernel (matmul_kernel) 被触发
      └→ Triton Backend (NPUTritonBackend)
          └→ codegen(): IR → RISC-V 汇编 → ELF
              └→ Runtime.load_kernel(elf)   ← 共享 Runtime
```

**Step 4: NPU 执行**

```
Runtime.gemm()
  └→ PCIe DMA: Host 内存 → LPDDR 数据区
  └→ 写参数块: A/B/C 地址 + M/N/K + dtype
  └→ OP_GEMM 命令写入 push buffer, 写 doorbell (BAR0[0x10] = put_ptr)
  └→ RISC-V 前端取命令 → CP dispatch → Compute Engine (VME)
      └→ RVV 向量指令 + zvt.macc 矩阵指令
  └→ 引擎完成写 semaphore → Host 轮询到
  └→ PCIe DMA: LPDDR → Host 内存（结果回传）
```

**Step 5: vLLM 输出**

```
logits → argmax → next_token
  └→ vLLM Scheduler: 加入 batch，下一步继续生成
```

---

## 五、sim 模式 vs hw 模式

学习阶段没有真实硬件怎么办？**仿真模式**。

```
sim 模式:
  Runtime.copy_tensor_to_npu() → 直接写 LPDDR 仿真区 (bytearray)
  Runtime.gemm() → 仿真前端在同一进程内取命令执行 (numpy 计算) 并写 semaphore
  对接: 无外部依赖 (纯 Python)

qemu / hw 模式:
  Runtime.copy_tensor_to_npu() → 编程 DMA 描述符 + doorbell (PCIe BAR)
  Runtime.gemm() → 命令写 push buffer + doorbell, 由 SoC 上的 RISC-V 固件执行
  对接: PCIe BAR (mmap 真实硬件) / ivshmem (QEMU)
```

**同一个 Runtime 类，通过 `mode` 参数切换**。sim 模式验证逻辑，hw 模式上真实硬件时只改一行：

```python
runtime = NPURuntime.instance(mode="sim")   # 仿真
runtime = NPURuntime.instance(mode="hw")    # 硬件
```

---

## 六、你需要学习哪些知识

按学习顺序排列，每块都标了"学到什么程度"：

### 6.1 Python 与 PyTorch 基础

| 知识点 | 学到什么程度 | 参考 |
|--------|------------|------|
| Python 装饰器、类、模块 | 能读懂 Triton Kernel 代码 | 任何 Python 教程 |
| `torch.nn.Module` | 能写一个简单模型 | PyTorch 官方教程 |
| `torch.Tensor` 和 `device` | 理解 CPU/GPU/NPU 的概念 | PyTorch 文档 |
| `torch.library` | 能注册自定义算子 | `examples/01_pytorch_custom_op/` |
| `torch.compile` | 理解图捕获和算子分发 | PyTorch 2.x 文档 |
| **privateuse1 机制** | 能注册自定义后端 | `examples/06_shared_runtime/pytorch_privateuse1.py` |

**建议**：先跑通 `custom_add_op.py`，理解 `torch.library.define/impl` 三步走。

### 6.2 Triton 算子开发

| 知识点 | 学到什么程度 | 参考 |
|--------|------------|------|
| Triton DSL 语法 | 能写 GEMM/Attention Kernel | `examples/02_triton_kernel/matmul_kernel.py` |
| `tl.load/store/dot` | 理解 block 编程模型 | Triton 官方教程 |
| `tl.program_id` 和 grid | 理解并行执行 | 同上 |
| Triton Backend 接口 | 能实现 `hash/supports/codegen` | `examples/06_shared_runtime/triton_backend.py` |
| IR → 汇编翻译 | 理解 `tl.dot → zvt.macc` 映射 | `npu_backend.py` 中的翻译表 |

**建议**：先跑 GPU 上的 Triton kernel（如果装了 Triton），再读 NPU 后端的翻译逻辑。

### 6.3 芯片与底层

| 知识点 | 学到什么程度 | 参考 |
|--------|------------|------|
| RISC-V 基础 | 知道 RV32I 是什么，有哪些指令 | RISC-V 规范（不需要全读） |
| RVV 向量扩展 | 理解 `vle32.v`、`vfredsum.vs` 等指令 | NPU `doc/overview.md` |
| VME 矩阵扩展 | 理解 `zvt.macc` 做 GEMM | NPU `doc/overview.md` |
| 内存层次 | 理解 ITCM/DTCM/DDR 的区别 | NPU `doc/integration_guide.md` |
| PCIe 基础 | 理解 BAR、MMIO、DMA 概念 | `examples/03_pcie_backend/pcie_device.py` |

**建议**：读 NPU 仓库的 `doc/overview.md` 和 `doc/integration_guide.md`——这是理解硬件的入口。

### 6.4 编译器原理

| 知识点 | 学到什么程度 | 参考 |
|--------|------------|------|
| 中间表示（IR） | 理解"前端 → IR → 后端"架构 | 编译器入门教材 |
| 汇编与链接 | 知道 `.s` → `.o` → `.elf` 流程 | `triton_backend.py` 的 `_asm_to_elf` |
| 代码生成 | 理解 IR 节点 → 指令序列的翻译 | `npu_backend.py` 的 `_translate` |
| 寄存器分配 | 知道为什么需要 prologue/epilogue | `triton_backend.py` 的汇编模板 |

**建议**：不需要系统学编译器，读懂 `triton_backend.py` 里 IR → 汇编的翻译逻辑就够了。

### 6.5 推理框架

| 知识点 | 学到什么程度 | 参考 |
|--------|------------|------|
| Transformer 架构 | 理解 Attention/MLP/RMSNorm | `deepseek_model.py` |
| Prefill vs Decode | 理解推理两阶段 | `docs/03_deepseek_integration.md` |
| KV Cache | 理解为什么要缓存 K/V | vLLM 文档 |
| PagedAttention | 理解分页管理 KV Cache | vLLM 论文 |
| Continuous Batching | 理解多请求调度 | vLLM 文档 |
| Platform Plugin | 能注册自定义平台 | `examples/06_shared_runtime/vllm_platform.py` |

**建议**：先理解 `deepseek_model.py` 的模型结构，再读 vLLM 的 Worker/ModelRunner 适配。

### 6.6 系统编程

| 知识点 | 学到什么程度 | 参考 |
|--------|------------|------|
| C/C++ 基础 | 能读懂 RVV intrinsic 代码 | NPU `sw/opt/litert-micro/*.cc` |
| Linux 驱动 | 理解 UIO/vfio-pci 映射 BAR | `pcie_device.py` 的 `_init_hw` |
| mmap | 理解用户态访问硬件寄存器 | `pcie_device.py` 的 BAR 映射 |
| DMA | 理解描述符环和 doorbell | `npu_memory.py` 的 `copy_h2d` |
| 同步机制 | 理解轮询/中断/屏障 | `pcie_device.py` 的 `wait_halted` |

**建议**：硬件阶段再深入。sim 模式下这些都可以跳过。

---

## 七、学习路线图

```
阶段 0 (1-2周): 环境
├── 读 NPU doc/overview.md（理解硬件）
├── 跑通 custom_add_op.py（理解 PyTorch 算子注册）
└── 跑通 test_integration.py（验证环境）

阶段 1 (2-3周): PyTorch 层
├── 深入 torch.library 机制
├── 理解 privateuse1 注册流程
├── 写一个自定义算子并 dispatch
└── 跑通 pytorch_privateuse1.py

阶段 2 (3-4周): Triton 层
├── 学 Triton DSL（跑 GPU kernel）
├── 理解 Triton IR 结构
├── 实现 NPU Backend 的翻译逻辑
└── 跑通 triton_backend.py 的 IR→汇编翻译

阶段 3 (2-3周): Runtime 层
├── 理解内存管理（ITCM/DTCM/DDR）
├── 实现 sim 模式的 copy/launch/sync
├── 对接 npu_v2_sim_pybind（如果可用）
└── 跑通 npu_runtime.py

阶段 4 (3-4周): vLLM 层
├── 理解 vLLM 架构（Engine/Scheduler/Worker）
├── 实现 NPUPlatform
├── 实现 NPUWorker
└── 跑通端到端推理

阶段 5 (4-6周): DeepSeek 集成
├── 理解 DeepSeek 架构（MLA + MoE）
├── 适配特殊算子（MoE router, MLA 投影）
├── 权重管理（分层存储, 按需搬运）
└── 性能优化（DMA 流水线, 算子融合）
```

---

## 八、常见问题

**Q: 我没有真实 NPU 硬件，能学吗？**
能。sim 模式用仿真器验证逻辑，所有代码都能跑。硬件阶段再切换 `mode="hw"`。

**Q: NPU 仓库里的 Google 栈和这个栈是什么关系？**
Google 用 LiteRT Micro + 手写 RVV C++（适合 TinyML）。我们用 PyTorch + Triton（适合 LLM）。底层都是 RISC-V RVV 指令，只是上层抽象不同。

**Q: 三层必须都实现吗？**
不一定。可以先只做 PyTorch 层（最简单），跑通后再加 Triton 和 vLLM。但最终目标是三层共享一套 Runtime。

**Q: 学到什么程度算"入门"？**
能独立完成：注册一个 PyTorch 自定义算子 → 写一个 Triton Kernel → 实现 Backend 翻译 → 跑通 sim 模式推理。这大约需要 3-4 个月业余时间。

---

## 九、文件导览

**完整代码**: https://github.com/andyzhenghome/npu-sw-stack

| 文件 | 干什么 | 什么时候读 | 仓库路径 |
|------|--------|-----------|---------|
| `runtime/npu_runtime.py` | 共享 Runtime 实现 | 阶段 3 | [runtime/](https://github.com/andyzhenghome/npu-sw-stack/tree/main/runtime) |
| `examples/06_shared_runtime/pytorch_privateuse1.py` | PyTorch 适配 | 阶段 1 | [examples/06_shared_runtime/](https://github.com/andyzhenghome/npu-sw-stack/tree/main/examples/06_shared_runtime) |
| `examples/06_shared_runtime/triton_backend.py` | Triton 适配 | 阶段 2 | 同上 |
| `examples/06_shared_runtime/vllm_platform.py` | vLLM 适配 | 阶段 4 | 同上 |
| `examples/01_pytorch_custom_op/custom_add_op.py` | 算子注册入门 | 阶段 0 | [examples/01_pytorch_custom_op/](https://github.com/andyzhenghome/npu-sw-stack/tree/main/examples/01_pytorch_custom_op) |
| `examples/02_triton_kernel/matmul_kernel.py` | Triton Kernel 入门 | 阶段 2 | [examples/02_triton_kernel/](https://github.com/andyzhenghome/npu-sw-stack/tree/main/examples/02_triton_kernel) |
| `examples/03_pcie_backend/pcie_device.py` | PCIe 硬件访问 | 阶段 3 | [examples/03_pcie_backend/](https://github.com/andyzhenghome/npu-sw-stack/tree/main/examples/03_pcie_backend) |
| `examples/05_deepseek_e2e/deepseek_model.py` | DeepSeek 模型 | 阶段 5 | [examples/05_deepseek_e2e/](https://github.com/andyzhenghome/npu-sw-stack/tree/main/examples/05_deepseek_e2e) |
| `docs/04_shared_runtime_architecture.md` | 三层共享架构详解 | 随时 | [docs/](https://github.com/andyzhenghome/npu-sw-stack/tree/main/docs) |
| `tests/test_integration.py` | 集成测试 | 每阶段结束 | [tests/](https://github.com/andyzhenghome/npu-sw-stack/tree/main/tests) |

---

## 十、一句话总结

**NPU 软件栈 = 三层框架（PyTorch/vLLM/Triton）各自通过官方插件机制注册，共享一套 Runtime，最终把高层模型代码翻译成 NPU 能执行的 RISC-V 指令。** 你的工作就是实现那个"翻译"——从 Triton DSL 到 RVV 汇编，从 torch.matmul 到 zvt.macc。
