# 三层共享 Runtime 架构

本文档描述 PyTorch / vLLM / Triton 三层框架如何通过各自的插件机制共享一套 NPU Runtime。

---

## 核心架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         用户请求 / 模型定义                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────┐  privateuse1   ┌────────────────────────────────┐    │
│  │  PyTorch    │ ─────────────→ │                                │    │
│  │             │  torch.library │                                │    │
│  │  · 模型定义  │  .impl(pu1)   │     NPU Runtime            │    │
│  │  · torch    │               │     (唯一实现, 三层共享)         │    │
│  │  .compile   │               │                                │    │
│  │  · tensor   │               │  · alloc()       内存分配       │    │
│  │  .to(pu1)   │               │  · copy_h2d()     Host→Device  │    │
│  └─────────────┘               │  · copy_d2h()     Device→Host  │    │
│                                │  · push_command() 命令提交        │    │
│  ┌─────────────┐  platform     │  · wait_semaphore() 等待完成        │    │
│  │  vLLM       │ ─────────────→ │                                │    │
│  │             │  plugin        │  ┌──────────────────────────┐  │    │
│  │  · Engine   │               │  │ PCIe Layer (hw/qemu 模式)     │  │    │
│  │  · Sched.   │               │  │  · BAR mmap (doorbell)              │  │    │
│  │  · Worker   │               │  │  · DMA → LPDDR              │  │    │
│  │  · PagedAttn│               │  │  · Semaphore 轮询            │  │    │
│  └─────────────┘               │  └──────────────────────────┘  │    │
│                                │  ┌──────────────────────────┐  │    │
│  ┌─────────────┐  hardware     │  │ Sim Layer (sim 模式)     │  │    │
│  │  Triton     │ ─────────────→ │  │  · Python bytearray│  │    │
│  │             │  backend      │  │  · 内存直接访问          │  │    │
│  │  · Kernel   │               │  └──────────────────────────┘  │    │
│  │  · IR 编译   │               │                                │    │
│  │  · 代码生成   │               └────────────────────────────────┘    │
│  └─────────────┘                                                       │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│                    NPU SoC (PCIe Device)                          │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  Scalar Core + RVV Vector Engine + VME Matrix Engine             │  │
│  │  ITCM (8KB) + DTCM (32KB) + DDR (64MB)                           │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 三层各自的插件机制

### 1. PyTorch: privateuse1

```
PyTorch 自定义后端机制 (privateuse1):

  torch.utils.rename_privateuse1_backend("npu")
      │
      ├── 设备字符串: "privateuseone"
      ├── tensor.to("privateuseone") 可用
      │
      └── 算子 dispatch:
          torch.library.define("npu::matmul", "(Tensor a, Tensor b) -> Tensor")
          torch.library.impl("npu::matmul", "privateuseone", matmul_fn)
              │
              └── matmul_fn() → NPURuntime (共享)
```

**关键点**:
- `privateuse1` 是 PyTorch 内部对"自定义后端"的命名
- 注册后, 设备字符串是 `privateuseone` (小写)
- 算子实现通过 `torch.library.impl(..., "privateuseone", fn)` 注册
- `fn` 内部调用共享 Runtime

**文件**: `examples/06_shared_runtime/pytorch_privateuse1.py`

```python
# 核心注册代码
torch.utils.rename_privateuse1_backend("npu")
torch.library.impl("npu::matmul", "privateuseone", matmul_pu1)

# matmul_pu1 内部调用共享 Runtime
def matmul_pu1(a, b):
    # gemm(): DMA 入 LPDDR → push buffer 命令 → 引擎 → semaphore → 读回
    return torch.from_numpy(runtime.gemm(a.numpy(), b.numpy()))
```

### 2. vLLM: Platform Plugin

```
vLLM 平台插件机制:

  vllm.platforms.current_platform = NPUPlatform
      │
      ├── get_device_name() → "npu"
      ├── get_device_total_memory() → 64MB
      ├── create_worker() → NPUWorker
      │
      └── Worker.execute_model()
          │
          └── model.forward() → PyTorch ops
              → privateuseone dispatch
              → NPURuntime (共享)
```

**关键点**:
- vLLM 通过 Platform 抽象管理设备
- Platform 提供设备信息 + Worker 工厂
- Worker 内部调用 PyTorch 模型 → 最终到共享 Runtime
- 注册方式: 直接赋值 / entry_points / `VLLM_PLATFORM` 环境变量

**文件**: `examples/06_shared_runtime/vllm_platform.py`

```python
class NPUPlatform:
    @staticmethod
    def get_device_name():
        return "npu"

    def create_worker(self, ...):
        return NPUWorker(runtime=self.runtime, ...)

# 注册
vllm.platforms.current_platform = NPUPlatform()
```

### 3. Triton: Hardware Backend

```
Triton 后端机制:

  triton.backends.register("npu", NPUTritonBackend)
      │
      ├── hash() → "npu-v1"
      ├── supports(op) → True/False
      ├── make_ir(kernel) → NPUIR
      ├── codegen(ir) → ELF binary
      │       │
      │       ├── IR → RISC-V 汇编
      │       ├── 汇编 → ELF (riscv32-unknown-elf-as/ld)
      │       └── Runtime.load_kernel(elf) → 共享
      │
      └── load_binary(path) → 预编译 ELF
```

**关键点**:
- Triton 后端是可插拔的代码生成器
- 实现 4 个核心接口: hash / supports / make_ir / codegen
- codegen 生成的 ELF 通过共享 Runtime 加载
- 注册方式: `triton.backends.register` / entry_points / `TRITON_DEFAULT_BACKEND`

**文件**: `examples/06_shared_runtime/triton_backend.py`

```python
class NPUTritonBackend:
    def hash(self): return "npu-v1"
    def supports(self, op): return supported_ops.get(op, False)
    def make_ir(self, kernel): return NPUIR(kernel)
    def codegen(self, ir, name):
        asm = self._ir_to_asm(ir, name)     # IR → RISC-V 汇编
        elf = self._asm_to_elf(asm, name)   # 汇编 → ELF
        self.runtime.load_kernel(elf)       # 共享 Runtime
        return elf
```

---

## 共享 Runtime

### 唯一实现

```python
# runtime/npu_runtime.py

class NPURuntime:
    _instance = None  # 单例

    @classmethod
    def instance(cls, mode="sim"):
        if cls._instance is None:
            cls._instance = cls(mode)
        return cls._instance
```

三层都调用同一个单例:

```python
# PyTorch 层
runtime = NPURuntime.instance("sim")
runtime.copy_tensor_to_npu(data)

# vLLM 层
platform = NPUPlatform()
platform.runtime.copy_tensor_to_npu(data)  # 同一个实例

# Triton 层
backend = NPUTritonBackend()
backend.runtime.load_kernel(elf)  # 同一个实例
```

### Runtime 接口

| 方法 | 说明 | 调用者 |
|------|------|--------|
| `alloc_lpddr(size)` | 在 LPDDR 数据区分配 | 三层都用 |
| `copy_tensor_to_npu(data)` | Host → LPDDR | 三层都用 |
| `copy_tensor_from_npu(addr, shape, dtype)` | LPDDR → Host | 三层都用 |
| `load_kernel(elf)` | 加载 kernel 二进制, 返回入口地址 | Triton |
| `gemm(a, b)` | GEMM (命令流 → Compute Engine) | PyTorch/Triton |
| `memcpy(src, dst, len)` | 拷贝 (命令流 → Copy Engine) | 三层都用 |
| `push_command(cmd)` | 命令提交 (push buffer + doorbell) | 三层都用 |
| `wait_semaphore(sem)` | 等待完成 | 三层都用 |
| `get_device_name()` | 设备名 | vLLM |
| `get_total_memory()` / `get_free_memory()` | 内存查询 | vLLM |

---

## 数据流: 一个推理请求的完整路径

```
用户: POST /v1/chat/completions {"prompt": "Hello"}

1. vLLM Engine 接收
   └→ vLLM Platform Plugin: NPUPlatform
       └→ NPUWorker.execute_model(input_ids)

2. PyTorch 模型前向
   └→ npu::matmul (privateuseone dispatch)
       └→ NPURuntime.copy_tensor_to_npu()   ← 共享 Runtime
       └→ NPURuntime.push_command(cmd)
       └→ NPURuntime.wait_semaphore(sem)
       └→ NPURuntime.copy_tensor_from_npu()

3. Triton 编译 (首次)
   └→ Triton Backend: NPUTritonBackend
       └→ codegen() → RISC-V ELF
       └→ NPURuntime.load_kernel()  ← 共享 Runtime

4. NPU 执行
   └→ PCIe DMA: Host → DTCM
   └→ Core: RVV + VME 计算
   └→ PCIe DMA: DTCM → Host
```

---

## 开发顺序

```
Phase 1: Runtime 基础
├── 实现 NPURuntime (内存 + 搬运 + 执行)
├── sim 模式: 对接 Python bytearray
└── 验证: 简单的 alloc/copy/launch

Phase 2: Triton Backend
├── 实现 NPUTritonBackend
├── Triton IR → RISC-V 汇编翻译
├── codegen → ELF → Runtime.load_kernel()
└── 验证: Triton kernel 在 NPU 上运行

Phase 3: PyTorch privateuse1
├── torch.utils.rename_privateuse1_backend("npu")
├── torch.library.impl(..., "privateuseone", fn)
├── fn 调用共享 Runtime
└── 验证: tensor.to("privateuseone") + 算子 dispatch

Phase 4: vLLM Platform Plugin
├── 实现 NPUPlatform
├── 注册: vllm.platforms.current_platform
├── NPUWorker + ModelRunner
└── 验证: 端到端推理

Phase 5: DeepSeek 集成
├── 模型权重加载到 NPU DDR
├── MLA + MoE 算子适配
├── 性能优化 (权重预取, DMA 流水线)
└── 验证: DeepSeek 推理输出正确
```

---

## 与 NPU Google 栈的关系

| | Google NPU 栈 | 本架构 (自研 NPU) |
|---|---|---|
| **算子实现** | 手写 RVV C++ (`__riscv_vle8_v_i8m1`) | Triton Backend 自动生成 |
| **框架** | LiteRT Micro (TFLite) | PyTorch + vLLM |
| **Runtime** | 嵌入式 (无 OS) | PCIe Runtime (有 OS) |
| **编译** | Bazel + RISC-V 工具链 | Triton + RISC-V 工具链 |
| **适用** | TinyML (手表/眼镜) | LLM 推理 (DeepSeek) |

**共同底层**: 两者最终都生成 RISC-V RVV 指令在 NPU 上执行。
区别在于上层抽象: Google 用手写 C++，我们用 Triton DSL 自动化。
