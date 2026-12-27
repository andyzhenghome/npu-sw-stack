# Command Processor 架构: 前端 RISC-V + 后端 CP

本文档描述基于 Command Processor 的 NPU SoC 架构,
与 NVIDIA/AMD 的做法对照,并说明 Host 软件栈如何交互。

---

## 一、架构总览 (NVIDIA/AMD 风格)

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
│  │  1. 构建命令包 → DMA 写入 SoC LPDDR                          │   │
│  │  2. 写 FE doorbell → 前端 RISC-V                             │   │
│  │  3. 轮询 LPDDR status → 等 CP 完成                           │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                        │ PCIe DMA                                    │
└────────────────────────┼────────────────────────────────────────────┘
                         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  SoC — 需要 QEMU                                                     │
│                                                                       │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ LPDDR (256 MB)                                               │   │
│  │ ┌──────────────────┐  ┌──────────────────────────────────┐  │   │
│  │ │ 命令包队列        │  │ 数据缓冲区                        │  │   │
│  │ │ [pkt0][pkt1]...  │  │ [weights][acts]...               │  │   │
│  │ └────────┬─────────┘  └──────────────┬───────────────────┘  │   │
│  └─────────┼─────────────────────────────┼──────────────────────┘   │
│            │                             │                          │
│  ┌─────────▼──────────────────────────────────────────────────────┐ │
│  │ 前端: RISC-V (取包 + 预处理)  ← NVIDIA front-end / AMD KCP    │ │
│  │  - doorbell 中断 → 从 LPDDR 取命令包                          │ │
│  │  - 解析命令类型, 校验合法性                                     │ │
│  │  - 填充后端 CP 内部队列                                        │ │
│  │  - 写回 status: PENDING → QUEUED                               │ │
│  └──────────────────────┬───────────────────────────────────────┘ │
│                         ▼                                           │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ 后端: Command Processor (CP) (dispatch)                      │   │
│  │  - 从内部队列取命令                                            │   │
│  │  - dispatch 到执行引擎                                        │   │
│  │  - 完成 → 写回 status: DONE → 通知 Host                       │   │
│  └───┬──────────────┬──────────────┬──────────────────────────┘   │
│      │              │              │                               │
│      ▼              ▼              ▼                               │
│  ┌────────┐  ┌──────────┐  ┌──────────┐                           │
│  │  NPU   │  │ 片上 DMA  │  │ 片上 MCU  │                           │
│  │ GEMM/  │  │ 数据搬运  │  │ 可信计算  │                           │
│  │ RVV/VME│  │ LPDDR↔DTCM│  │ 管理     │                           │
│  └────────┘  └──────────┘  └──────────┘                           │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 二、与 NVIDIA / AMD 的对照

| 对比项 | 你的架构 | NVIDIA | AMD |
|--------|---------|--------|-----|
| **前端取包** | RISC-V (doorbell → 取包 → 解析) | GPU front-end command processor | KCP (Kernel Command Processor) |
| **后端 dispatch** | CP (队列 → dispatch) | 3D/Compute/Copy Engine dispatch | 3D/Compute/Copy Engine dispatch |
| **命令提交** | DMA 写命令包到 LPDDR | DMA 写 push buffer 到 VRAM | DMA 写 indirect buffer 到 VRAM |
| **通知机制** | FE doorbell 寄存器 | doorbell 寄存器 (MMIO) | doorbell 寄存器 (MMIO) |
| **完成通知** | 命令包 status 写回 LPDDR | interrupt + semaphore | interrupt + semaphore |
| **执行引擎** | NPU / DMA / MCU | 3D / Compute / Copy / Video | 3D / Compute / Copy / Video |
| **可信计算** | MCU 管理 | Secure Firmware (CC mode) | PSP (SEV-SNP) |

**结论: 你的架构与 NVIDIA/AMD 完全一致** — 前端取包预处理, 后端 CP dispatch,
Host 通过 DMA + doorbell 提交, 设备端完成写回状态。

---

## 三、命令包状态机

```
Host 提交                前端 RISC-V              后端 CP                Host 轮询
    │                        │                       │                      │
    │── DMA 写命令包 ──────→ │                       │                      │
    │── FE doorbell ───────→ │                       │                      │
    │                        │── 取包, 解析 ──────→  │                      │
    │                        │── 填 CP 队列 ──────→  │                      │
    │                        │── status=QUEUED ───→ │ (LPDDR)              │
    │                        │                       │── dispatch ──────→  │
    │                        │                       │── NPU/DMA/MCU 执行  │
    │                        │                       │── status=DONE ───→ │
    │                        │                       │                      │── 轮询到 DONE
    │                        │                       │                      │── 读结果
```

状态流转 (命令包 status 字段, 写回 LPDDR):
```
PENDING (Host 写入) → QUEUED (前端取走) → DONE (CP 完成)
                                          → FAULT (出错)
```

---

## 四、命令包格式 (64 bytes)

```
┌──────────────────────────────────────────────────────────────┐
│ Header (16 bytes)                                            │
│  ├── packet_id:  u32  (Host 用于 poll)                     │
│  ├── cmd_type:   u8   (GEMM/DMA/MCU_TASK/RVV_OP/FENCE)      │
│  ├── status:     u8   (PENDING/QUEUED/DONE/FAULT)           │
│  ├── priority:   u8   (0=normal, 1=high)                     │
│  ├── seq:        u32  (序列号)                              │
│  └── flags:      u32  (bit0=needs_reply)                     │
│                                                              │
│ Parameters (32 bytes, 命令相关)                               │
│  ├── param0: A地址 / src_addr / entry_addr                   │
│  ├── param1: B地址 / dst_addr / param                        │
│  ├── param2: C地址 / length / M                              │
│  ├── param3:          / N                                    │
│  ├── param4:          / K                                    │
│  ├── param5: kernel入口                                      │
│  ├── param6: 数据指针0                                       │
│  └── param7: 数据指针1                                       │
│                                                              │
│ Trailer (16 bytes)                                           │
│  └── data_ptrs[0..3]: u32 × 4 (LPDDR 数据地址)              │
└──────────────────────────────────────────────────────────────┘
```

---

## 五、命令类型与 dispatch

| 命令类型 | cmd_type | CP dispatch 到 | 说明 |
|---------|----------|---------------|------|
| `CMD_GEMM` | 0x01 | NPU (VME) | 矩阵乘加: C = A × B |
| `CMD_DMA` | 0x02 | 片上 DMA | 数据搬运: LPDDR ↔ DTCM |
| `CMD_MCU_TASK` | 0x03 | 片上 MCU | 可信计算管理任务 |
| `CMD_RVV_OP` | 0x04 | NPU (RVV) | 向量运算 |
| `CMD_FENCE` | 0x05 | CP | 同步屏障 |
| `CMD_MEMCPY` | 0x06 | 片上 DMA | 内存拷贝 |

---

## 六、MCU: 片上可信计算管理

MCU 对应 NVIDIA Secure Firmware / AMD PSP 的角色:

| 功能 | MCU | NVIDIA | AMD |
|------|-----|--------|-----|
| 安全启动 | MCU 固件验证 | GPU boot ROM | PSP boot ROM |
| 密钥管理 | MCU key vault | KEK hierarchy | PSP key vault |
| Attestation | MCU 生成 quote | CC mode attestation | PSP attestation |
| 隔离执行 | MCU 管理 TEE | CC mode memory encrypt | SEV-SNP VM encrypt |

MCU 通过 `CMD_MCU_TASK` 命令包接收 Host 任务:
- 安全启动验证
- 密钥管理操作
- Attestation 请求
- TEE 分区管理

---

## 七、QEMU 环境对接

### Host 侧 (不需要 QEMU)
Host 直接跑软件栈,通过 PCIe DMA 访问 SoC LPDDR。

### SoC 侧 (QEMU RISC-V)
```bash
qemu-system-riscv64 \
    -M virt \
    -kernel soc_kernel \          # 含前端 RISC-V + CP 固件
    -device ivshmem,shm=coralnpu,size=0x10000000 \  # 256MB = LPDDR
    -nographic
```

Host 通过 `/dev/shm/coralnpu` 访问 LPDDR (Runtime mode="qemu")。

---

## 八、Runtime 接口 (三层共享)

```python
runtime = CoralNPURuntime.instance(mode="qemu")

# GEMM: 命令包 → 前端取包 → CP dispatch → NPU
C = runtime.gemm(A, B)

# DMA: 命令包 → CP dispatch → 片上 DMA
runtime.dma_copy(src, dst, length)

# MCU: 命令包 → CP dispatch → 可信计算
runtime.mcu_task(entry_addr, param)

# RVV: 命令包 → CP dispatch → NPU RVV
runtime.rvv_op(kernel_addr, inputs, outputs)

# Fence: 同步屏障
runtime.fence()
```
