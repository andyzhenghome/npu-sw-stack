# Command Processor 架构: 命令包驱动的 NPU 软件栈

本文档描述基于 Command Processor (CP) 的 NPU SoC 架构,
以及 Host 软件栈如何通过命令包与此架构交互。

---

## 一、架构总览

```
┌──────────────────────────────────────────────────────────────────────┐
│  Host (x86) — 不需要 QEMU                                            │
│                                                                       │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐                     │
│  │ PyTorch    │  │ vLLM       │  │ Triton     │                     │
│  │ privateuse1│  │ platform   │  │ hw backend │                     │
│  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘                     │
│        └───────────────┼───────────────┘                             │
│                        ▼                                            │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ CoralNPURuntime                                               │   │
│  │  1. 构建命令包 (CommandPacket)                                │   │
│  │  2. DMA: 命令包 + 数据 → SoC LPDDR                          │   │
│  │  3. 写 doorbell → 通知 CP                                    │   │
│  │  4. 轮询 LPDDR → 等待 CP 完成                                │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                        │ PCIe DMA                                    │
└────────────────────────┼────────────────────────────────────────────┘
                         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  SoC (RISC-V + Command Processor) — 需要 QEMU                       │
│                                                                       │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ LPDDR (256 MB)                                               │   │
│  │ ┌──────────────────────────────────┐ ┌────────────────────┐ │   │
│  │ │ 命令包队列 (64 KB)               │ │ 数据缓冲区          │ │   │
│  │ │ [pkt0][pkt1][pkt2]...           │ │ [weights][acts]... │ │   │
│  │ │  ↑ Host DMA 写入                │ │  ↑ Host DMA 写入    │ │   │
│  │ └──────────────┬───────────────────┘ └─────────┬──────────┘ │   │
│  └───────────────┼─────────────────────────────────┼────────────┘   │
│                  │ RISC-V 取包                     │              │
│                  ▼                                │              │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ RISC-V 前置处理                                              │   │
│  │  - 从 LPDDR 取命令包                                         │   │
│  │  - 解析命令类型                                             │   │
│  │  - 填充 CP 队列                                             │   │
│  └──────────────────────┬─────────────────────────────────────┘   │
│                         ▼                                           │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ Command Processor (CP)                                       │   │
│  │  ├── 命令队列 (从 RISC-V 接收)                               │   │
│  │  ├── dispatch: 按任务类型分发                                │   │
│  │  └── 完成状态写回 LPDDR → 通知 Host                          │   │
│  └───┬──────────────┬──────────────┬──────────────────────────┘   │
│      │              │              │                               │
│      ▼              ▼              ▼                               │
│  ┌────────┐  ┌──────────┐  ┌──────────┐                           │
│  │  NPU   │  │ 片上 DMA  │  │ 片上 MCU  │                           │
│  │ GEMM/  │  │ 数据搬运  │  │ 控制流    │                           │
│  │ RVV/VME│  │ LPDDR↔DTCM│  │ 调度/中断 │                           │
│  └────────┘  └──────────┘  └──────────┘                           │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 二、命令包格式

```
Command Packet (64 bytes, 写入 LPDDR):
┌──────────────────────────────────────────────────────────────┐
│ Header (16 bytes)                                            │
│  ├── packet_id:  u32  (自增 ID, Host 用于 poll)             │
│  ├── cmd_type:   u8   (GEMM/DMA/MCU_TASK/RVV_OP/FENCE)      │
│  ├── status:     u8   (PENDING/DONE/FAULT) ← CP 写回         │
│  ├── priority:   u8   (0=normal, 1=high)                     │
│  ├── seq:        u32  (序列号)                               │
│  └── flags:      u32  (bit0=needs_reply)                     │
│                                                              │
│ Parameters (32 bytes, 命令相关)                               │
│  ├── param0: A地址 / src_addr / entry_addr                   │
│  ├── param1: B地址 / dst_addr / param                        │
│  ├── param2: C地址 / length / M                               │
│  ├── param3:          / N                                    │
│  ├── param4:          / K                                    │
│  ├── param5: kernel入口                                      │
│  ├── param6: 数据指针0                                       │
│  └── param7: 数据指针1                                       │
│                                                              │
│ Trailer (16 bytes)                                           │
│  ├── data_ptrs[0..3]: u32 × 4 (输入/输出 LPDDR 地址)        │
│  └── reserved                                                │
└──────────────────────────────────────────────────────────────┘
```

---

## 三、命令类型与 dispatch

| 命令类型 | cmd_type | dispatch 到 | 说明 |
|---------|----------|------------|------|
| `CMD_GEMM` | 0x01 | NPU (VME) | 矩阵乘加: C = A × B |
| `CMD_DMA` | 0x02 | 片上 DMA | 数据搬运: LPDDR ↔ DTCM |
| `CMD_MCU_TASK` | 0x03 | 片上 MCU | 控制流任务 |
| `CMD_RVV_OP` | 0x04 | NPU (RVV) | 向量运算 |
| `CMD_FENCE` | 0x05 | CP | 同步屏障: 等之前所有命令 |
| `CMD_MEMCPY` | 0x06 | 片上 DMA | 内存拷贝 |

---

## 四、完整执行流程

### 4.1 GEMM 示例

```
Host 侧 (Runtime.gemm):
  1. DMA: A[128,128] → LPDDR data[0x10000]
  2. DMA: B[128,128] → LPDDR data[0x20000]
  3. 构建 CMD_GEMM 命令包:
     param0=A_addr, param1=B_addr, param2=C_addr, param3=M, param4=N, param5=K
  4. DMA: 命令包 → LPDDR cmd_queue[0x000]
  5. 写 doorbell: BAR0[0x10] = packet_id  → 通知 CP
  6. 轮询 LPDDR cmd_queue[0x000] 的 status 字段
     → status == DONE → 完成

SoC 侧:
  7. RISC-V 检测到 doorbell → 从 LPDDR 取命令包
  8. RISC-V 解析命令 → 填充 CP 队列
  9. CP dispatch CMD_GEMM → NPU
  10. NPU 执行 GEMM (VME 矩阵引擎)
  11. CP 写回 status = DONE → Host 轮询到
```

### 4.2 数据流

```
Host 内存                    LPDDR                     NPU/DTCM
┌──────────┐               ┌──────────┐              ┌──────────┐
│ A tensor │ ──DMA──→     │ A buffer │ ──DMA──→    │ A tile   │
│ B tensor │ ──DMA──→     │ B buffer │ ──DMA──→    │ B tile   │
│ (cmd pkt)│ ──DMA──→     │ cmd queue│ ──RISC-V──→│ CP queue │
│          │              │          │             │          │
│ C tensor │ ←──DMA──     │ C buffer │ ←──DMA──   │ C tile   │
└──────────┘               └──────────┘              └──────────┘
     ↑                         ↑                         ↑
  PyTorch                  PCIe DMA                  CP dispatch
  Runtime                  (Host→SoC)               (SoC 内部)
```

---

## 五、Runtime 接口 (三层共享)

```python
runtime = CoralNPURuntime.instance(mode="qemu")

# GEMM: 提交命令包 → CP dispatch 到 NPU
C = runtime.gemm(A, B)

# DMA: 提交命令包 → CP dispatch 到片上 DMA
runtime.dma_copy(src_addr, dst_addr, length)

# MCU: 提交命令包 → CP dispatch 到片上 MCU
runtime.mcu_task(entry_addr, param)

# RVV: 提交命令包 → CP dispatch 到 NPU RVV 引擎
runtime.rvv_op(kernel_addr, input_ptrs, output_ptrs)

# Fence: 同步屏障
runtime.fence()
```

---

## 六、QEMU 环境对接

### 6.1 Host 侧 (不需要 QEMU)

Host 直接跑软件栈，通过 PCIe DMA 访问 SoC 的 LPDDR。

### 6.2 SoC 侧 (QEMU RISC-V)

QEMU 模拟 RISC-V + CP + NPU + DMA + MCU。

```bash
# QEMU SoC: 模拟完整 SoC
qemu-system-riscv64 \
    -M virt \
    -kernel soc_kernel \          # 含 RISC-V 前置处理 + CP 固件
    -device ivshmem,shm=coralnpu,size=0x10000000 \  # 256MB 共享内存 = LPDDR
    -nographic

# Host 侧: 通过 /dev/shm/coralnpu 访问 LPDDR
# Runtime mode="qemu" 自动映射
```

### 6.3 LPDDR 访问方式

| 模式 | LPDDR 访问 | 命令包提交 | 完成等待 |
|------|-----------|-----------|---------|
| sim | Python bytearray | 直接写 | 直接读 |
| qemu | ivshmem /dev/shm | DMA → shared mem | 轮询 shared mem |
| hw | PCIe DMA → LPDDR | DMA → LPDDR | 轮询 LPDDR |

---

## 七、与之前架构的区别

| 之前 (直接寄存器) | 现在 (Command Processor) |
|---|---|
| Host 写 CSR 寄存器直接启动 NPU | Host 提交命令包, CP dispatch |
| Host 控制 NPU 执行流 | CP 管理执行流, Host 只提交任务 |
| 无队列, 一次一个命令 | 命令队列, 支持批量提交 |
| 无前置处理 | RISC-V 前置处理命令包 |
| 完成靠 CSR 状态 | 完成靠 LPDDR 命令包状态 |
| 类似 GPU 的 "直接 mode" | 类似 AMD GPU 的 "ring buffer mode" |

**优势**:
- Host 只需构建命令包, 不关心 SoC 内部调度
- CP 可以优化 dispatch 顺序, 做命令合并
- 支持异步提交 (批量提交命令包, 异步等待完成)
- 类似 AMD command processor, 可扩展性好
