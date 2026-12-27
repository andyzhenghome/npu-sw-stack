# QEMU 双虚拟机环境: bringup 软件栈指南

本文档描述如何用两个 QEMU 虚拟机构建 NPU 软件栈的 bringup 环境,
以及 Runtime 如何在这套环境中工作。

---

## 一、为什么用两个 QEMU

```
┌────────────────────────────────┐         ┌────────────────────────────────┐
│  QEMU Host (x86 Linux)         │  PCIe   │  QEMU SoC (RISC-V Linux)       │
│                                │ (emulated)│                               │
│  ┌──────────────────────────┐  │         │  ┌──────────────────────────┐ │
│  │ PyTorch / vLLM / Triton  │  │         │  │ CoralNPU Core             │ │
│  │ 软件栈运行在这里           │  │ ──────→ │  │  Scalar + RVV + VME      │ │
│  └──────────────────────────┘  │         │  └──────────────────────────┘ │
│  ┌──────────────────────────┐  │         │  ┌──────────────────────────┐ │
│  │ CoralNPURuntime          │──┘         │  │ PCIe Endpoint (emulated) │ │
│  │  mode="qemu"              │            │  │  BAR0: CSR               │ │
│  └──────────────────────────┘            │  │  BAR1: DTCM              │ │
│                                          │  │  BAR2: DMA Ring          │ │
│                                          │  │  BAR3: DDR               │ │
│                                          │  └──────────────────────────┘ │
└──────────────────────────────────────────┘ └────────────────────────────────┘
```

**核心思路**: QEMU SoC 模拟的是**真实硬件行为**——BAR 可以 mmap、DMA 可以编程、
CSR 可以读写。所以 Runtime 必须走 hw 路径,否则 PCIe/DMA/CSR 代码永远不会被测试。

---

## 二、Runtime 三种模式的选择

```
┌──────────────────────────────────────────────────────────────────────────┐
│  模式      │ 走 PCIe/DMA/CSR? │ 对端是什么    │ 什么时候用              │
├──────────────────────────────────────────────────────────────────────────┤
│  "sim"     │ 否 (纯 Python)   │ 内存字典      │ 快速单元测试           │
│            │                  │              │ 验证逻辑正确性          │
│            │                  │              │ 不需要任何虚拟机        │
├──────────────────────────────────────────────────────────────────────────┤
│  "qemu"    │ 是 (走 BAR mmap) │ QEMU SoC     │ bringup 阶段           │
│            │                  │ PCIe 设备    │ 测试完整软件栈          │
│            │                  │              │ 集成测试                │
├──────────────────────────────────────────────────────────────────────────┤
│  "hw"      │ 是 (走 BAR mmap) │ 真实 NPU     │ 生产环境               │
│            │                  │ PCIe 硬件    │ 最终验证                │
└──────────────────────────────────────────────────────────────────────────┘

关键: "qemu" 和 "hw" 走完全相同的代码路径 (PCIeDevice),
      区别只在于 PCIe 设备是 QEMU 模拟的还是真实的。
      "sim" 模式跳过所有 PCIe/DMA/CSR 代码。
```

### 代码中的模式切换

```python
# 单元测试: 不需要 QEMU
runtime = CoralNPURuntime.instance(mode="sim")

# bringup: 连接 QEMU SoC
runtime = CoralNPURuntime.instance(mode="qemu")

# 生产: 连接真实硬件
runtime = CoralNPURuntime.instance(mode="hw")
```

---

## 三、QEMU 环境如何与软件栈对接

### 3.1 PCIe 设备访问路径对比

```
真实硬件 (hw):
  Host 用户态 → /dev/uio0 (UIO 驱动) → mmap BAR → 读写寄存器
                ↓
  QEMU (qemu):
  Host 用户态 → sysfs resource 或 /dev/mem → mmap BAR → 读写寄存器
                ↓
  仿真 (sim):
  Host Python → 内存字典 → 直接读写 (无硬件抽象)
```

### 3.2 PCIeDevice 的 QEMU 适配

```python
# pcie_device.py 中的 QEMU 初始化
def _init_qemu(self):
    # 1. 读取 PCIe 配置空间 (QEMU 也通过 sysfs 暴露)
    with open(f"{self.sysfs_path}/vendor", "r") as f:
        vendor_id = f.read().strip()

    # 2. 映射 BAR
    for bar_idx in range(4):
        resource_path = f"{self.sysfs_path}/resource{bar_idx}"
        try:
            # 方式 1: sysfs resource (推荐)
            with open(resource_path, "r+b") as f:
                self.bars[bar_idx] = bytearray(f.read(bar_size))
        except (FileNotFoundError, PermissionError):
            # 方式 2: 回退到模拟 BAR
            self.bars[bar_idx] = bytearray(bar_size)
```

### 3.3 DMA 在 QEMU 中的行为

```
真实硬件 DMA:
  Host DDR ──PCIe DMA──→ NPU DTCM (物理搬运, 有延迟)

QEMU DMA:
  Host 内存 ──QEMU 内存拷贝──→ QEMU SoC 内存 (进程内, 很快)

对上层代码透明:
  Runtime.copy_h2d() → PCIeDevice.write_dma_descriptor() → ring_doorbell()
  不管底层是真实 DMA 还是 QEMU 内存拷贝, 接口完全相同。
```

---

## 四、开发工作流

### 4.1 三阶段递进

```
阶段 1: sim 模式 (无 QEMU)
├── 目的: 验证软件栈逻辑正确性
├── 环境: 任何有 Python 的机器
├── 运行: python3 tests/test_integration.py
├── 验证: 算子注册、内存分配、数据拷贝逻辑
└── 输出: 单元测试通过

阶段 2: qemu 模式 (双 QEMU)
├── 目的: 验证完整软件栈 (含 PCIe/DMA/CSR)
├── 环境: Host QEMU (x86) + SoC QEMU (RISC-V)
├── 运行: CoralNPURuntime.instance(mode="qemu")
├── 验证: BAR mmap、DMA 描述符、CSR 寄存器、kernel 加载执行
└── 输出: bringup 测试通过

阶段 3: hw 模式 (真实硬件)
├── 目的: 生产验证
├── 环境: Host (x86) + PCIe NPU SoC
├── 运行: CoralNPURuntime.instance(mode="hw")
├── 验证: 真实 PCIe DMA、真实时序
└── 输出: 生产就绪
```

### 4.2 具体步骤

```bash
# === 阶段 1: sim 模式 (现在就能跑) ===
cd npu-sw-stack
python3 tests/test_integration.py        # 15 passed

# === 阶段 2: qemu 模式 (需要 QEMU) ===

# 终端 1: 启动 QEMU SoC (RISC-V, 模拟 CoralNPU + PCIe)
qemu-system-riscv64 \
    -M virt,highmem=on \
    -kernel linuxImage \
    -append "root=/dev/vda console=ttyS0" \
    -drive file=rootfs.ext4,format=raw \
    -device pcie-root-port,port=0,chassis=0 \
    -device coralnpu-pci,bdf=01:00.0 \    # 模拟 CoralNPU PCIe 设备
    -nographic

# 终端 2: 启动 QEMU Host (x86, 运行软件栈)
qemu-system-x86_64 \
    -M pc \
    -kernel linuxImage \
    -append "root=/dev/vda console=ttyS0" \
    -drive file=rootfs.ext4,format=raw \
    -device pcie-root-port,port=0,chassis=0 \  # PCIe 桥接到 SoC
    -netdev user,id=net0 \
    -device e1000,netdev=net0 \
    -nographic

# 在 Host QEMU 中运行软件栈
cd npu-sw-stack
python3 -c "
from runtime.coralnpu_runtime import CoralNPURuntime
rt = CoralNPURuntime.instance(mode='qemu', bdf='0000:01:00.0')
rt.init_device()
print('QEMU mode connected:', rt.get_device_name())
"
```

---

## 五、QEMU SoC 的 PCIe 设备模拟

### 5.1 需要模拟什么

QEMU SoC 需要暴露一个 PCIe 设备,包含:

| BAR | 大小 | 内容 | 访问方式 |
|-----|------|------|---------|
| BAR0 | 4 KB | CSR 控制寄存器 | mmap + 读写 32-bit |
| BAR1 | 1 MB | DTCM 数据空间 | mmap + 读写任意 |
| BAR2 | 4 KB | DMA 描述符环 | mmap + 读写描述符 |
| BAR3 | 64 MB | 外部 DDR 窗口 | mmap + 读写任意 |

### 5.2 QEMU 实现方式

**方式 A: QEMU 自定义 PCIe 设备 (推荐)**

```c
// QEMU 自定义设备 (类似 CoralNPU PCIe Endpoint)
// 注册为 -device coralnpu-pci

static void coralnpu_pci_realize(DeviceState *dev, Error **errp)
{
    // 分配 BAR 内存
    memory_region_init_ram(&dev-> BAR0, ...);  // CSR
    memory_region_init_ram(&dev-> BAR1, ...);  // DTCM
    pci_register_bar(&dev->pdev, 0, ...);     // BAR0
    pci_register_bar(&dev->pdev, 1, ...);     // BAR1
}

// BAR0 读写 → 触发 SoC 侧 CoralNPU 执行
static const MemoryRegionOps coralnpu_csr_ops = {
    .read = coralnpu_csr_read,
    .write = coralnpu_csr_write,  // 写 PC_START → 启动 NPU
};

// DMA doorbell → 触发 QEMU 内存拷贝
static void coralnpu_doorbell_write(void *opaque, hwaddr addr, uint64_t val)
{
    // 读取 DMA 描述符, 执行内存拷贝
    dma_desc_t desc;
    memcpy(&desc, dev->dma_ring + desc_idx * 16, sizeof(desc));
    memcpy((void*)desc.dst, (void*)desc.src, desc.length);
}
```

**方式 B: QEMU ivshmem (共享内存)**

```bash
qemu-system-riscv64 \
    -device ivshmem,shm=coralnpu_shm,size=0x10000000 \
    # Host 通过 /dev/shm/coralnpu_shm 访问
```

---

## 六、sim → qemu → hw 的代码路径

```
Runtime.copy_h2d(data, addr):
│
├── mode="sim":
│   self._sim_memory[addr] = data.copy()    ← 纯 Python 字典
│
├── mode="qemu":
│   self._pcie.write_dma_descriptor(...)    ← PCIeDevice (QEMU BAR)
│   self._pcie.ring_doorbell()              ← 写 BAR0 寄存器
│   self._pcie.wait_dma()                   ← 轮询 BAR0 状态
│
└── mode="hw":
    self._pcie.write_dma_descriptor(...)    ← PCIeDevice (真实 BAR)
    self._pcie.ring_doorbell()             ← 真实 doorbell
    self._pcie.wait_dma()                  ← 真实 DMA 完成
```

**关键**: qemu 和 hw 的代码路径完全相同,只是 PCIeDevice 内部
BAR 映射方式不同 (QEMU sysfs resource vs UIO driver)。

---

## 七、常见问题

**Q: QEMU SoC 的 CoralNPU 核心怎么模拟?**
A: 两种方式:
1. QEMU 内嵌 RISC-V CPU + CoralNPU 行为模型 (慢但准确)
2. QEMU 只模拟 PCIe 接口, 计算部分用 Verilator 仿真器 (快但需要额外进程)

**Q: DMA 在 QEMU 中怎么工作?**
A: QEMU 的 PCIe DMA 本质是进程内内存拷贝。Host 写 DMA 描述符到 BAR2,
doorbell 触发 QEMU 执行 memcpy。对上层代码完全透明。

**Q: QEMU 环境能跑多快?**
A: 比真实硬件慢 10-100 倍,但比 Verilator 仿真快得多。
bringup 阶段够用,性能测试需要真实硬件。

**Q: 需要 root 权限吗?**
A: sysfs resource 映射需要 root。可以配置 udev 规则让非 root 用户访问。
