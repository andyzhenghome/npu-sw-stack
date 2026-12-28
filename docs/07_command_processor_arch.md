# NVIDIA 架构对齐: Push Buffer + Doorbell + Semaphore + Engine

本文档描述与 NVIDIA GPU 完全对齐的 NPU SoC 架构,
以及 Host 软件栈如何交互。

---

## 一、NVIDIA GPU 架构 (Ampere/Hopper)

```
┌──────────────────────────────────────────────────────────────────────┐
│  Host (x86)                                                          │
│                                                                       │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐                     │
│  │ PyTorch    │  │ vLLM       │  │ Triton     │                     │
│  │ privateuse1│  │ platform   │  │ hw backend │                     │
│  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘                     │
│        └───────────────┼───────────────┘                             │
│                        ▼                                            │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ NPURuntime (NVIDIA-style)                                │   │
│  │  1. 构建 push buffer (线性命令流)                             │   │
│  │  2. DMA → LPDDR push buffer                                  │   │
│  │  3. 写 doorbell → 推进 put pointer                           │   │
│  │  4. 轮询 semaphore → 等引擎完成                              │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                        │ PCIe DMA                                    │
└────────────────────────┼────────────────────────────────────────────┘
                         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  SoC (RISC-V 前端 + CP)                                            │
│                                                                       │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ LPDDR (256 MB)                                               │   │
│  │ ┌────────────────────────┐  ┌────────────────────────────┐  │   │
│  │ │ Push Buffer (命令流)    │  │ 数据缓冲区                  │  │   │
│  │ │ [cmd][cmd][cmd]...     │  │ [weights][acts][sem]...   │  │   │
│  │ │ put_ptr →               │  │                            │  │   │
│  │ └───────────┬────────────┘  └──────────────┬─────────────┘  │   │
│  └─────────────┼────────────────────────────────┼───────────────┘   │
│                │                                  │                   │
│  ┌─────────────▼────────────────────────────────────────────────┐  │
│  │ 前端: RISC-V (取命令 + 预处理)                               │  │
│  │  - doorbell 中断 → 检测 put_ptr 前进                        │  │
│  │  - 从 push buffer 取命令 (get_ptr 前进)                      │  │
│  │  - 解析命令 → 填入命令处理器队列                             │  │
│  │  - 写 semaphore (引擎完成时)                                  │  │
│  └──────────────────────┬─────────────────────────────────────┘  │
│                         ▼                                           │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ Command Processor (CP) — 后端 dispatch                        │  │
│  │  - 从队列取命令 → dispatch 到引擎                            │  │
│  │  - 引擎完成 → 写 semaphore → 通知 Host                       │  │
│  └───┬──────────────┬──────────────┬──────────────────────────┘  │
│      │              │              │                               │
│      ▼              ▼              ▼                               │
│  ┌────────┐  ┌──────────┐  ┌──────────┐                           │
│  │Compute │  │  Copy     │  │Management│                           │
│  │Engine  │  │  Engine   │  │Engine    │                           │
│  │(NPU    │  │ (DMA)    │  │(MCU)     │                           │
│  │VME/RVV)│  │          │  │          │                           │
│  └────────┘  └──────────┘  └──────────┘                           │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 二、NVIDIA 关键机制 (与你的架构完全一致)

| NVIDIA 机制 | 你的架构 | 说明 |
|------------|---------|------|
| **Push Buffer** | LPDDR 命令流区域 | 线性命令流, 不是离散命令包 |
| **Put Pointer** | `put_ptr` (Host 写) | Host 写命令时前进 |
| **Get Pointer** | RISC-V 内部维护 | RISC-V 取命令时前进 |
| **Doorbell** | BAR0[0x10] MMIO 写 | 写 put_ptr → 通知 RISC-V 前端 |
| **RISC-V** | RISC-V 前端 | 取命令 → 解析 → 填 CP 队列 |
| **CP** | Command Processor | dispatch 到引擎 |
| **Semaphore** | LPDDR semaphore 区域 | 引擎完成写 semaphore → Host 轮询 |
| **Compute Engine** | NPU (VME + RVV) | 矩阵/向量运算 |
| **Copy Engine** | 片上 DMA | 数据搬运 |
| **Management Engine** | MCU | 可信计算管理 |

---

## 三、命令格式 (NVIDIA 紧凑 10-byte)

```
Push Buffer 中的命令 (10 bytes each):
┌──────────────────────────────────────────────────────────┐
│  op:       u8  (操作码: GEMM/RVV/MEMCPY/MCU_TASK/FENCE)  │
│  engine:   u8  (Compute/Copy/Mgmt)                      │
│  param0:   u16 (地址低16位 或 维度)                      │
│  param1:   u16 (地址高16位 或 维度)                      │
│  param2:   u16 (地址低16位 或 长度)                      │
│  param3:   u16 (地址高16位 或 长度)                      │
└──────────────────────────────────────────────────────────┘

地址编码: 32-bit = param1:param0 (高:低)
命令参数: param0:param1 = 参数块地址, param2:param3 = semaphore 地址
参数块 (u32 数组, 在 LPDDR data 区, 由引擎定义):
  GEMM   : [A 地址, B 地址, C 地址, M, N, K, dtype 编码]
  MEMCPY : [src, dst, length]
```

---

## 四、完整执行流程 (GEMM 示例)

```
Host 侧 (Runtime.gemm):
  1. DMA: A[128,128] → LPDDR data[0x10000]
  2. DMA: B[128,128] → LPDDR data[0x20000]
  3. 分配 semaphore @ LPDDR sem_base
  4. 写 OP_GEMM 命令到 push buffer (put_ptr 前进)
  5. 写 doorbell: BAR0[0x10] = put_ptr → 通知 RISC-V 前端
  6. 轮询 semaphore: DMA 读 sem_addr → 值变化 → 完成
  7. DMA: C → Host

SoC 侧:
  8. RISC-V doorbell 中断 → 检测 put_ptr 前进
  9. RISC-V 从 push buffer 取命令 (get_ptr 前进)
  10. RISC-V 解析 → 填 CP 队列
  11. CP dispatch OP_GEMM → Compute Engine (NPU VME)
  12. Compute Engine 完成 → 写 semaphore
  13. Host 轮询到 semaphore → 完成
```

---

## 五、与之前 CommandPacket 架构的区别

| 之前 (CommandPacket) | 现在 (NVIDIA Push Buffer) |
|---|---|
| 离散 64-byte 命令包 | 线性 10-byte 命令流 |
| PENDING→QUEUED→DONE 状态机 | 无状态机, semaphore 通知 |
| doorbell 写 packet_id | doorbell 写 put_ptr |
| Host 轮询命令包 status | Host 轮询 semaphore |
| 前端/后端分离显式 | RISC-V 内部处理 |

**NVIDIA 的优势**: push buffer 是线性流, RISC-V 顺序取命令,
不需要离散包管理, 更高效, 与 CUDA 驱动行为一致。

---

## 六、QEMU 环境

### Host 侧 (不需要 QEMU)
Host 直接跑软件栈,通过 PCIe DMA 访问 SoC LPDDR。

### SoC 侧 (QEMU RISC-V)
```bash
qemu-system-riscv64 \
    -M virt \
    -kernel soc_kernel \          # 含 RISC-V + CP + 引擎固件
    -device ivshmem,shm=npu,size=0x10000000 \  # 256MB = LPDDR
    -nographic
```

---

## 七、Runtime 接口 (NVIDIA 风格)

```python
runtime = NPURuntime.instance(mode="qemu")

# GEMM: push buffer 命令 → RISC-V → CP → Compute Engine → semaphore
C = runtime.gemm(A, B)

# Memcpy: push buffer 命令 → Copy Engine → semaphore
runtime.memcpy(src, dst, length)

# MCU: push buffer 命令 → Management Engine → semaphore
runtime.mcu_task(entry_addr, param)

# RVV: push buffer 命令 → Compute Engine → semaphore
runtime.rvv_op(kernel_addr, inputs, outputs)

# Fence: 同步屏障 (不等待 semaphore)
runtime.fence()

# Host ↔ LPDDR 数据搬运 (三层共用)
addr = runtime.copy_tensor_to_npu(A)          # Host → LPDDR
A2 = runtime.copy_tensor_from_npu(addr, A.shape, A.dtype)   # LPDDR → Host

# kernel 加载 (Triton backend)
entry = runtime.load_kernel(elf)

# 批量提交: 连续写 push buffer, 一次 doorbell
runtime.submit_work(cmds, sem)
```
