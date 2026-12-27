# QEMU 环境: 单 QEMU bringup 指南

本文档描述如何用**一个 QEMU**（只模拟 SoC 侧）构建 NPU 软件栈的 bringup 环境。

---

## 一、架构: 只有一个 QEMU

```
┌──────────────────────────────────────────────────────────────────┐
│  Host (x86 Linux) — 不需要 QEMU                                   │
│                                                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ PyTorch / vLLM / Triton / NPURuntime                      │   │
│  │  mode="qemu": 通过 ivshmem 访问 SoC LPDDR                │   │
│  └──────────────────────────┬───────────────────────────────┘   │
│                             │ /dev/shm/npu_shm (共享内存)        │
└─────────────────────────────┼────────────────────────────────────┘
                              │
┌─────────────────────────────┼────────────────────────────────────┐
│  QEMU SoC (RISC-V) — 唯一需要 QEMU 的地方                        │
│                             ▼                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ RISC-V 前端: doorbell → 取命令 → 解析 → 填 CP 队列       │   │
│  └──────────────────────────┬───────────────────────────────┘   │
│                             ▼                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ CP: dispatch → Compute(NPU) / Copy(DMA) / Mgmt(MCU)     │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  LPDDR: push buffer + data + semaphore (通过 ivshmem 暴露)     │
└──────────────────────────────────────────────────────────────────┘
```

**Host 不需要 QEMU**。Host 是真实 x86 Linux，直接跑软件栈。
通过 ivshmem 共享内存访问 QEMU SoC 的 LPDDR。

---

## 二、Runtime 模式选择

```
┌──────────────────────────────────────────────────────────────────┐
│  模式      │ 走 PCIe/DMA? │ 对端是什么    │ 什么时候用           │
├──────────────────────────────────────────────────────────────────┤
│  "sim"     │ 否 (Python)  │ 内存字典      │ 快速单元测试         │
│            │              │              │ 验证逻辑正确性         │
├──────────────────────────────────────────────────────────────────┤
│  "qemu"    │ 是           │ QEMU SoC     │ bringup 阶段         │
│            │ (ivshmem)    │ (一个 QEMU)  │ 测试完整软件栈         │
├──────────────────────────────────────────────────────────────────┤
│  "hw"      │ 是           │ 真实 NPU     │ 生产环境              │
│            │ (PCIe DMA)   │ PCIe 硬件    │ 最终验证              │
└──────────────────────────────────────────────────────────────────┘
```

---

## 三、单 QEMU 环境搭建

### 3.1 启动 QEMU SoC (唯一需要 QEMU 的地方)

```bash
# 一个 QEMU: 模拟 RISC-V SoC (前端 + CP + 引擎)
qemu-system-riscv64 \
    -M virt \
    -kernel soc_kernel \              # 含 RISC-V 前端 + CP 固件
    -device ivshmem,shm=npu_shm,size=0x10000000 \  # 256MB = LPDDR
    -nographic
```

### 3.2 Host 侧 (不需要 QEMU)

```bash
# Host 直接跑软件栈 (你的 WSL / 物理机 / 任何 x86 Linux)
cd npu-sw-stack

# 通过 /dev/shm/npu_shm 访问 SoC LPDDR
python3 -c "
from runtime.npu_runtime import NPURuntime
rt = NPURuntime.instance(mode='qemu')
rt.init_device()
print('QEMU SoC connected:', rt.get_device_name())
"
```

---

## 四、Host 如何访问 QEMU SoC 的 LPDDR

| 模式 | LPDDR 访问方式 | 命令提交 | 完成等待 |
|------|-------------|---------|---------|
| sim | Python bytearray | 直接写 | 直接读 |
| qemu | `/dev/shm/npu_shm` (ivshmem) | DMA → shared mem | 轮询 shared mem |
| hw | PCIe DMA → LPDDR | DMA → LPDDR | 轮询 LPDDR |

**qemu 模式**: Host 通过 ivshmem 共享内存文件 `/dev/shm/npu_shm` 访问 SoC LPDDR。
Host 写 push buffer → doorbell → RISC-V 取命令 → CP dispatch → 引擎完成 → 写 semaphore → Host 轮询。

---

## 五、开发工作流

```
阶段 1: sim 模式 (无 QEMU)
├── 任何有 Python 的机器
├── python3 tests/test_integration.py
└── 验证: 算子注册、内存分配、push buffer 逻辑

阶段 2: qemu 模式 (一个 QEMU SoC)
├── 启动一个 QEMU RISC-V
├── NPURuntime.instance(mode="qemu")
├── 验证: push buffer、doorbell、semaphore、RISC-V 取命令
└── bringup 测试通过

阶段 3: hw 模式 (真实硬件)
├── Host (x86) + PCIe NPU SoC
├── NPURuntime.instance(mode="hw")
└── 生产验证
```

---

## 六、常见问题

**Q: Host 需要 QEMU 吗？**
不需要。Host 是真实 x86 Linux，直接跑软件栈。只有 SoC 侧需要 QEMU 模拟 RISC-V。

**Q: 为什么只用一个 QEMU？**
Host 侧跑的是普通 x86 程序（PyTorch/vLLM/Triton），不需要模拟。只有 SoC 侧的 RISC-V + CP + 引擎需要 QEMU 模拟。Host 通过 ivshmem 共享内存与 QEMU SoC 通信。

**Q: DMA 在 QEMU 中怎么工作？**
QEMU 的 PCIe DMA 本质是进程内内存拷贝。Host 写命令到 `/dev/shm/npu_shm`，doorbell 触发 QEMU 执行 memcpy。对上层代码完全透明。

**Q: 需要 root 权限吗？**
ivshmem 共享内存文件默认需要 root。可以配置 udev 规则让非 root 用户访问。
