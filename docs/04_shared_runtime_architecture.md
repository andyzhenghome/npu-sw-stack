# 三层共享 Runtime 架构

本文档描述 PyTorch / vLLM / Triton 三层框架如何通过各自的插件机制共享一套 CoralNPU Runtime。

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
│  │  · 模型定义  │  .impl(pu1)   │     CoralNPU Runtime            │    │
│  │  · torch    │               │     (唯一实现, 三层共享)         │    │
│  │  .compile   │               │                                │    │
│  │  · tensor   │               │  · alloc()       内存分配       │    │
│  │  .to(pu1)   │               │  · copy_h2d()     Host→Device  │    │
│  └─────────────┘               │  · copy_d2h()     Device→Host  │    │
│                                │  · launch_kernel() 执行        │    │
│  ┌─────────────┐  platform     │  · sync()          同步        │    │
│  │  vLLM       │ ─────────────→ │                                │    │
│  │             │  plugin        │  ┌──────────────────────────┐  │    │
│  │  · Engine   │               │  │ PCIe Layer (hw 模式)     │  │    │
│  │  · Sched.   │               │  │  · BAR mmap              │  │    │
│  │  · Worker   │               │  │  · DMA Ring              │  │    │
│  │  · PagedAttn│               │  │  · CSR 寄存器            │  │    │
│  └─────────────┘               │  └──────────────────────────┘  │    │
│                                │  ┌──────────────────────────┐  │    │
│  ┌─────────────┐  hardware     │  │ Sim Layer (sim 模式)     │  │    │
│  │  Triton     │ ─────────────→ │  │  · coralnpu_v2_sim_pybind│  │    │
│  │             │  backend      │  │  · 内存直接访问          │  │    │
│  │  · Kernel   │               │  └──────────────────────────┘  │    │
│  │  · IR 编译   │               │                                │    │
│  │  · 代码生成   │               └────────────────────────────────┘    │
│  └─────────────┘                                                       │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│                    CoralNPU SoC (PCIe Device)                          │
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

  torch._C._register_private_use1_backend("coralnpu")
      │
      ├── 设备字符串: "privateuseone"
      ├── tensor.to("privateuseone") 可用
      │
      └── 算子 dispatch:
          torch.library.define("coralnpu::matmul", "Tensor(Tensor, Tensor) -> Tensor")
          torch.library.impl("coralnpu::matmul", "privateuseone", matmul_fn)
              │
              └── matmul_fn() → CoralNPURuntime (共享)
```

**关键点**:
- `privateuse1` 是 PyTorch 内部对"自定义后端"的命名
- 注册后, 设备字符串是 `privateuseone` (小写)
- 算子实现通过 `torch.library.impl(..., "privateuseone", fn)` 注册
- `fn` 内部调用共享 Runtime

**文件**: `examples/06_shared_runtime/pytorch_privateuse1.py`

```python
# 核心注册代码
torch._C._register_private_use1_backend("coralnpu")
torch.library.impl("coralnpu::matmul", "privateuseone", matmul_pu1)

# matmul_pu1 内部调用共享 Runtime
def matmul_pu1(a, b):
    npu_a = runtime.copy_tensor_to_npu(a.numpy())
    npu_b = runtime.copy_tensor_to_npu(b.numpy())
    runtime.launch_kernel(...)
    runtime.sync()
    return runtime.copy_tensor_from_npu(...)
```

### 2. vLLM: Platform Plugin

```
vLLM 平台插件机制:

  vllm.platforms.current_platform = CoralNPUPlatform
      │
      ├── get_device_name() → "coralnpu"
      ├── get_device_total_memory() → 64MB
      ├── create_worker() → CoralNPUWorker
      │
      └── Worker.execute_model()
          │
          └── model.forward() → PyTorch ops
              → privateuseone dispatch
              → CoralNPURuntime (共享)
```

**关键点**:
- vLLM 通过 Platform 抽象管理设备
- Platform 提供设备信息 + Worker 工厂
- Worker 内部调用 PyTorch 模型 → 最终到共享 Runtime
- 注册方式: 直接赋值 / entry_points / `VLLM_PLATFORM` 环境变量

**文件**: `examples/06_shared_runtime/vllm_platform.py`

```python
class CoralNPUPlatform:
    @staticmethod
    def get_device_name():
        return "coralnpu"

    def create_worker(self, ...):
        return CoralNPUWorker(runtime=self.runtime, ...)

# 注册
vllm.platforms.current_platform = CoralNPUPlatform()
```

### 3. Triton: Hardware Backend

```
Triton 后端机制:

  triton.backends.register("coralnpu", CoralNPUTritonBackend)
      │
      ├── hash() → "coralnpu-v1"
      ├── supports(op) → True/False
      ├── make_ir(kernel) → CoralNPUIR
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
class CoralNPUTritonBackend:
    def hash(self): return "coralnpu-v1"
    def supports(self, op): return supported_ops.get(op, False)
    def make_ir(self, kernel): return CoralNPUIR(kernel)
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
# runtime/coralnpu_runtime.py

class CoralNPURuntime:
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
runtime = CoralNPURuntime.instance("sim")
runtime.copy_tensor_to_npu(data)

# vLLM 层
platform = CoralNPUPlatform()
platform.runtime.copy_tensor_to_npu(data)  # 同一个实例

# Triton 层
backend = CoralNPUTritonBackend()
backend.runtime.load_kernel(elf)  # 同一个实例
```

### Runtime 接口

| 方法 | 说明 | 调用者 |
|------|------|--------|
| `alloc_itcm(size)` | 分配指令内存 | Triton (加载 kernel) |
| `alloc_dtcm(size)` | 分配数据内存 | 三层都用 |
| `alloc_ddr(size)` | 分配 DDR (权重) | vLLM/PyTorch |
| `copy_h2d(data, addr)` | Host → Device | 三层都用 |
| `copy_d2h(addr, shape)` | Device → Host | 三层都用 |
| `load_kernel(elf)` | 加载 kernel | Triton |
| `launch_kernel(addr, params)` | 启动执行 | 三层都用 |
| `sync()` | 等待完成 | 三层都用 |
| `get_device_name()` | 设备名 | vLLM |
| `get_total_memory()` | 总内存 | vLLM |

---

## 数据流: 一个推理请求的完整路径

```
用户: POST /v1/chat/completions {"prompt": "Hello"}

1. vLLM Engine 接收
   └→ vLLM Platform Plugin: CoralNPUPlatform
       └→ CoralNPUWorker.execute_model(input_ids)

2. PyTorch 模型前向
   └→ coralnpu::matmul (privateuseone dispatch)
       └→ CoralNPURuntime.copy_h2d()     ← 共享 Runtime
       └→ CoralNPURuntime.launch_kernel()
       └→ CoralNPURuntime.sync()
       └→ CoralNPURuntime.copy_d2h()

3. Triton 编译 (首次)
   └→ Triton Backend: CoralNPUTritonBackend
       └→ codegen() → RISC-V ELF
       └→ CoralNPURuntime.load_kernel()  ← 共享 Runtime

4. NPU 执行
   └→ PCIe DMA: Host → DTCM
   └→ Core: RVV + VME 计算
   └→ PCIe DMA: DTCM → Host
```

---

## 开发顺序

```
Phase 1: Runtime 基础
├── 实现 CoralNPURuntime (内存 + 搬运 + 执行)
├── sim 模式: 对接 coralnpu_v2_sim_pybind
└── 验证: 简单的 alloc/copy/launch

Phase 2: Triton Backend
├── 实现 CoralNPUTritonBackend
├── Triton IR → RISC-V 汇编翻译
├── codegen → ELF → Runtime.load_kernel()
└── 验证: Triton kernel 在 NPU 上运行

Phase 3: PyTorch privateuse1
├── torch._C._register_private_use1_backend("coralnpu")
├── torch.library.impl(..., "privateuseone", fn)
├── fn 调用共享 Runtime
└── 验证: tensor.to("privateuseone") + 算子 dispatch

Phase 4: vLLM Platform Plugin
├── 实现 CoralNPUPlatform
├── 注册: vllm.platforms.current_platform
├── CoralNPUWorker + ModelRunner
└── 验证: 端到端推理

Phase 5: DeepSeek 集成
├── 模型权重加载到 NPU DDR
├── MLA + MoE 算子适配
├── 性能优化 (权重预取, DMA 流水线)
└── 验证: DeepSeek 推理输出正确
```

---

## 与 CoralNPU Google 栈的关系

| | Google CoralNPU 栈 | 本架构 (自研 NPU) |
|---|---|---|
| **算子实现** | 手写 RVV C++ (`__riscv_vle8_v_i8m1`) | Triton Backend 自动生成 |
| **框架** | LiteRT Micro (TFLite) | PyTorch + vLLM |
| **Runtime** | 嵌入式 (无 OS) | PCIe Runtime (有 OS) |
| **编译** | Bazel + RISC-V 工具链 | Triton + RISC-V 工具链 |
| **适用** | TinyML (手表/眼镜) | LLM 推理 (DeepSeek) |

**共同底层**: 两者最终都生成 RISC-V RVV 指令在 CoralNPU 上执行。
区别在于上层抽象: Google 用手写 C++，我们用 Triton DSL 自动化。
