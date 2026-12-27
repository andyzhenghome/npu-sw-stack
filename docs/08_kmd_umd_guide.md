# KMD / UMD 开发指南: NPU PCIe 驱动

## 一、KMD 和 UMD 是什么

```
┌──────────────────────────────────────────────────────────────────┐
│  用户空间 (User Space) — UMD                                     │
│                                                                  │
│  PyTorch / vLLM / Triton / NPURuntime                          │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ UMD (User Mode Driver)                                   │   │
│  │  - mmap BAR (通过 KMD 映射)                              │   │
│  │  - ioctl (配置设备, 提交命令)                            │   │
│  │  - 读写寄存器 (doorbell, semaphore)                      │   │
│  │  - 你的 pcie_device.py 本质上就是 UMD 的 Python 绑定      │   │
│  └──────────────────────────────────────────────────────────┘   │
│                              │ ioctl / mmap / read / write      │
├──────────────────────────────┼───────────────────────────────────┤
│  内核空间 (Kernel Space) — KMD                                    │
│                              ▼                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ KMD (Kernel Mode Driver) — Linux 内核模块 (.ko)          │   │
│  │  - PCIe 设备探测 (probe)                                  │   │
│  │  - BAR 映射 (pci_enable_device + pci_request_region)      │   │
│  │  - DMA 映射 (IOMMU, dma_map_single)                      │   │
│  │  - 中断处理 (request_irq, MSI-X)                         │   │
│  │  - 字符设备 /dev/npu (供 UMD 打开)                        │   │
│  │  - ioctl 处理 (UMD → KMD 命令通道)                        │   │
│  └──────────────────────────────────────────────────────────┘   │
│                              │                                    │
│                              ▼                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  NPU SoC (PCIe Device)                                   │   │
│  │  BAR0: CSR 寄存器 (doorbell, status)                     │   │
│  │  BAR1: LPDDR 窗口 (push buffer, data, semaphore)         │   │
│  └──────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

**简单说**:
- **KMD** = 内核模块, 负责"占坑" PCIe 设备, 映射 BAR, 管理 DMA, 处理中断
- **UMD** = 用户库, 通过 KMD 暴露的接口 (mmap/ioctl) 操作设备
- 你的 `pcie_device.py` 就是 UMD, 只是用 Python 写的

---

## 二、三种开发路线

| 路线 | KMD | UMD | 复杂度 | 适用场景 |
|------|-----|-----|--------|---------|
| **A: UIO/vfio-pci** | 不需要 (内核通用驱动) | 直接 mmap BAR | 低 | 学习/原型 |
| **B: 简单字符设备** | 自定义 .ko (字符设备) | ioctl + mmap | 中 | 产品原型 |
| **C: 完整 KMD** | 完整 PCIe 驱动 (DMA, 中断, 电源管理) | 完整 UMD 库 | 高 | 生产 |

**推荐路线**: A → B → C 递进

---

## 三、路线 A: UIO/vfio-pci (无自定义 KMD)

### 原理

Linux 内核自带的 `uio_pci_generic` 或 `vfio-pci` 驱动:
- 自动探测 PCIe 设备
- 暴露 `/dev/uio0` (UIO) 或 `/dev/vfio/0` (VFIO)
- UMD 直接 mmap BAR, 读写寄存器

### UMD 代码 (你现在的 pcie_device.py 就是这个)

```python
# UMD: 直接映射 BAR (UIO 驱动已映射)
import mmap
import os

class PCIeDeviceUMD:
    def __init__(self, bdf="0000:01:00.0"):
        # 1. 找到 UIO 设备 (内核已映射 BAR)
        uio_num = self._find_uio_for_bdf(bdf)
        uio_path = f"/dev/uio{uio_num}"

        # 2. mmap BAR0 (CSR) 和 BAR1 (LPDDR 窗口)
        self.bar0_fd = os.open(uio_path, os.O_RDWR)
        self.bar0 = mmap.mmap(self.bar0_fd, 4096, offset=0)    # BAR0: CSR
        self.bar1 = mmap.mmap(self.bar0_fd, 0x10000000, offset=4096)  # BAR1: LPDDR

    def write_bar0(self, offset, value):
        """写 CSR 寄存器 (doorbell 等)"""
        struct.pack_into("<I", self.bar0, offset, value)

    def read_bar0(self, offset):
        """读 CSR 寄存器 (status 等)"""
        return struct.unpack_from("<I", self.bar0, offset)[0]

    def write_lpddr(self, offset, data):
        """写 LPDDR (push buffer, data)"""
        self.bar1[offset:offset + len(data)] = data

    def read_lpddr(self, offset, size):
        """读 LPDDR (semaphore)"""
        return bytes(self.bar1[offset:offset + size])
```

### 加载 UIO 驱动

```bash
# 绑定 uio_pci_generic 到你的 NPU PCIe 设备
echo uio_pci_generic | sudo tee /sys/bus/pci/devices/0000:01:00.0/driver_override
echo 0000:01:00.0 | sudo tee /sys/bus/pci/drivers/uio_pci_generic/bind
# 现在 /dev/uio0 可用
```

**优点**: 不需要写 KMD, 5 分钟能跑
**缺点**: 无中断处理 (只能轮询), 无 DMA 管理 (需 UMD 自己管 IOMMU)

---

## 四、路线 B: 简单字符设备 KMD

### KMD 代码 (内核模块)

```c
// npu_kmd.c — 简单字符设备 KMD
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/fs.h>
#include <linux/miscdevice.h>
#include <linux/slab.h>

#define DRIVER_NAME "npu_kmd"
#define BAR0_SIZE 0x1000      // 4KB CSR
#define BAR1_SIZE 0x10000000  // 256MB LPDDR 窗口

// PCIe 设备数据
struct npu_dev {
    void __iomem *bar0;   // CSR 寄存器
    void __iomem *bar1;   // LPDDR 窗口
    struct pci_dev *pdev;
};

// PCIe probe: 设备插入时调用
static int npu_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
    struct npu_dev *dev;
    int ret;

    // 1. 启用 PCIe 设备
    ret = pci_enable_device(pdev);
    if (ret) return ret;

    // 2. 请求 BAR 区域
    pci_request_regions(pdev, DRIVER_NAME);

    // 3. 映射 BAR0 (CSR)
    dev->bar0 = pci_iomap(pdev, 0, BAR0_SIZE);
    if (!dev->bar0) goto err;

    // 4. 映射 BAR1 (LPDDR 窗口)
    dev->bar1 = pci_iomap(pdev, 1, BAR1_SIZE);
    if (!dev->bar1) goto err;

    // 5. 启用 DMA (IOMMU)
    pci_set_dma_mask(pdev, DMA_BIT_MASK(64));
    pci_set_consistent_dma_mask(pdev, DMA_BIT_MASK(64));

    // 6. 保存到 pci_drvdata
    pci_set_drvdata(pdev, dev);

    printk(KERN_INFO "npu_kmd: probed " DRIVER_NAME "\n");
    return 0;

err:
    pci_release_regions(pdev);
    pci_disable_device(pdev);
    return -ENOMEM;
}

// PCIe remove: 设备拔出时调用
static void npu_remove(struct pci_dev *pdev)
{
    struct npu_dev *dev = pci_get_drvdata(pdev);
    pci_iounmap(pdev, dev->bar0);
    pci_iounmap(pdev, dev->bar1);
    pci_release_regions(pdev);
    pci_disable_device(pdev);
    printk(KERN_INFO "npu_kmd: removed\n");
}

// PCIe 设备 ID 表
static const struct pci_device_id npu_ids[] = {
    { PCI_DEVICE(0x1234, 0x5678) },  // 你的 VENDOR_ID, DEVICE_ID
    { 0, }
};
MODULE_DEVICE_TABLE(pci, npu_ids);

// PCIe 驱动结构
static struct pci_driver npu_pci_driver = {
    .name     = DRIVER_NAME,
    .id_table = npu_ids,
    .probe    = npu_probe,
    .remove   = npu_remove,
};

// misc 设备 (暴露 /dev/npu 给 UMD)
static struct miscdevice npu_misc = {
    .minor = MISC_DYNAMIC_MINOR,
    .name  = "npu",
};

// UMD mmap: 映射 BAR 到用户空间
static int npu_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct npu_dev *dev = file->private_data;
    unsigned long offset = vma->vm_pgoff << PAGE_SHIFT;
    size_t size = vma->vm_end - vma->vm_start;

    if (offset == 0) {
        // BAR0: CSR
        return remap_pfn_range(vma, vma->vm_start,
                               pci_resource_start(dev->pdev, 0) >> PAGE_SHIFT,
                               size, vma->vm_page_prot);
    } else {
        // BAR1: LPDDR
        return remap_pfn_range(vma, vma->vm_start,
                               pci_resource_start(dev->pdev, 1) >> PAGE_SHIFT,
                               size, vma->vm_page_prot);
    }
}

// UMD open: 保存设备指针
static int npu_open(struct inode *inode, struct file *file)
{
    // 实际: 从 miscdevice 获取 npu_dev
    file->private_data = ...;
    return 0;
}

// 文件操作
static const struct file_operations npu_fops = {
    .owner   = THIS_MODULE,
    .open    = npu_open,
    .mmap    = npu_mmap,
    // .unlocked_ioctl = npu_ioctl,  // 可选: ioctl 接口
};

// 模块初始化
static int __init npu_init(void)
{
    int ret;

    // 注册 PCIe 驱动
    ret = pci_register_driver(&npu_pci_driver);
    if (ret) return ret;

    // 注册 misc 设备 (/dev/npu)
    ret = misc_register(&npu_misc);
    if (ret) {
        pci_unregister_driver(&npu_pci_driver);
        return ret;
    }

    printk(KERN_INFO "npu_kmd: loaded\n");
    return 0;
}

static void __exit npu_exit(void)
{
    misc_deregister(&npu_misc);
    pci_unregister_driver(&npu_pci_driver);
    printk(KERN_INFO "npu_kmd: unloaded\n");
}

module_init(npu_init);
module_exit(npu_exit);
MODULE_LICENSE("GPL");
```

### 编译

```makefile
# Makefile
obj-m += npu_kmd.o

all:
    make -C /lib/modules/$(shell uname -r)/build M=$(PWD) modules

clean:
    make -C /lib/modules/$(shell uname -r)/build M=$(PWD) clean
```

```bash
make && sudo insmod npu_kmd.ko
# /dev/npu 自动创建
ls -la /dev/npu
```

### UMD 代码 (C 库)

```c
// npu_umd.c — 用户模式驱动库
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int fd;              // /dev/npu 文件描述符
    volatile uint32_t *bar0;   // CSR 寄存器 (doorbell, status)
    volatile uint8_t  *bar1;   // LPDDR 窗口 (push buffer, data, semaphore)
} npu_umd_t;

// 打开设备
npu_umd_t *npu_open(void)
{
    npu_umd_t *umd = calloc(1, sizeof(npu_umd_t));
    umd->fd = open("/dev/npu", O_RDWR);
    if (umd->fd < 0) { free(umd); return NULL; }

    // mmap BAR0 (CSR, 4KB)
    umd->bar0 = mmap(NULL, 0x1000, PROT_READ | PROT_WRITE,
                     MAP_SHARED, umd->fd, 0);

    // mmap BAR1 (LPDDR, 256MB)
    umd->bar1 = mmap(NULL, 0x10000000, PROT_READ | PROT_WRITE,
                     MAP_SHARED, umd->fd, 0x1000);

    return umd;
}

// 写 CSR 寄存器 (doorbell)
void npu_write_csr(npu_umd_t *umd, uint32_t offset, uint32_t value)
{
    umd->bar0[offset / 4] = value;
}

// 读 CSR 寄存器 (status)
uint32_t npu_read_csr(npu_umd_t *umd, uint32_t offset)
{
    return umd->bar0[offset / 4];
}

// 写 LPDDR (push buffer 命令)
void npu_push_command(npu_umd_t *umd, uint32_t offset, void *cmd, size_t len)
{
    memcpy((void*)(umd->bar1 + offset), cmd, len);
}

// 写 doorbell (通知 RISC-V 前端)
void npu_ring_doorbell(npu_umd_t *umd, uint32_t put_ptr)
{
    npu_write_csr(umd, 0x10, put_ptr);  // DOORBELL
}

// 轮询 semaphore
int npu_wait_semaphore(npu_umd_t *umd, uint32_t sem_addr, uint32_t timeout_ms)
{
    volatile uint32_t *sem = (uint32_t*)(umd->bar1 + sem_addr);
    // 实际: 加超时逻辑
    while (*sem == 0) { /* 轮询 */ }
    return 0;
}

// 关闭
void npu_close(npu_umd_t *umd)
{
    munmap((void*)umd->bar0, 0x1000);
    munmap((void*)umd->bar1, 0x10000000);
    close(umd->fd);
    free(umd);
}
```

### UMD 代码 (Python ctypes 绑定)

```python
# pcie_device.py — UMD 的 Python 绑定
import ctypes
import mmap
import os
import struct

class NPUPybind:
    """UMD Python 绑定: 通过 /dev/npu 访问设备"""

    def __init__(self, device="/dev/npu"):
        # 打开字符设备
        self.fd = os.open(device, os.O_RDWR)

        # mmap BAR0 (CSR, 4KB)
        self.bar0 = mmap.mmap(self.fd, 4096, offset=0, access=mmap.Access.Write)

        # mmap BAR1 (LPDDR, 256MB)
        self.bar1 = mmap.mmap(self.fd, 256 * 1024 * 1024,
                              offset=4096, access=mmap.Access.Write)

    def write_bar0(self, offset, value):
        """写 CSR 寄存器"""
        struct.pack_into("<I", self.bar0, offset, value)

    def read_bar0(self, offset):
        """读 CSR 寄存器"""
        return struct.unpack_from("<I", self.bar0, offset)[0]

    def write_lpddr(self, offset, data):
        """写 LPDDR"""
        self.bar1[offset:offset + len(data)] = data

    def read_lpddr(self, offset, size):
        """读 LPDDR"""
        return bytes(self.bar1[offset:offset + size])

    def ring_doorbell(self, put_ptr):
        """写 doorbell → 通知 RISC-V 前端"""
        self.write_bar0(0x10, put_ptr)

    def push_command(self, cmd_bytes):
        """写命令到 push buffer"""
        offset = self.put_ptr - self.push_buffer_base
        self.write_lpddr(offset, cmd_bytes)
        self.put_ptr += len(cmd_bytes)

    def __del__(self):
        self.bar0.close()
        self.bar1.close()
        os.close(self.fd)
```

---

## 五、路线 C: 完整 KMD (生产级)

在路线 B 基础上增加:

| 功能 | KMD 实现 | 说明 |
|------|---------|------|
| **中断处理** | `request_irq()` + MSI-X | RISC-V 前端完成时触发中断, 唤醒 UMD 轮询 |
| **DMA 引擎** | `dma_map_single()` + `dmaengine` | KMD 管理 DMA 描述符, UMD 提交 DMA 任务 |
| **电源管理** | `pm_runtime` | 挂起/恢复, 省电 |
| **错误处理** | PCIe AER + 自定义错误码 | 设备故障恢复 |
| **多进程** | `dma_parms` + `open()` 计数 | 多 UMD 实例安全访问 |

---

## 六、与你的 Runtime 的关系

```
你的 NPURuntime (npu_runtime.py)
    │
    ├── mode="sim": 纯 Python, 不碰 KMD/UMD
    │
    ├── mode="qemu": 通过 ivshmem /dev/shm 访问 SoC
    │   └── 不需要 KMD (QEMU 模拟 PCIe)
    │
    └── mode="hw": 通过 UMD 访问真实硬件
        ├── UMD (pcie_device.py): /dev/npu → mmap BAR → 读写寄存器
        ├── KMD (npu_kmd.ko): /dev/npu 字符设备 + BAR 映射
        └── PCIe 设备: BAR0 CSR + BAR1 LPDDR
```

**关键**: UMD 的接口 (write_bar0, read_bar0, write_lpddr, read_lpddr)
在 sim/qemu/hw 三种模式下**完全相同**, 只是底层实现不同:
- sim: Python bytearray
- qemu: /dev/shm mmap
- hw: /dev/npu mmap (KMD 映射的 BAR)

---

## 七、开发顺序建议

```
1. 先用 UIO (路线 A) 验证 UMD 逻辑
   echo uio_pci_generic > .../driver_override
   python3 pcie_device.py  # 直接 mmap /dev/uio0

2. 再写简单 KMD (路线 B) 验证完整流程
   make && sudo insmod npu_kmd.ko
   python3 pcie_device.py  # 通过 /dev/npu

3. 最后加中断/DMA/电源管理 (路线 C) 做生产
```

---

## 八、常见问题

**Q: sim/qemu 模式需要 KMD 吗？**
不需要。sim 模式纯 Python, qemu 模式用 ivshmem 共享内存, 都不经过内核驱动。

**Q: hw 模式必须写 KMD 吗？**
不一定。可以用 UIO/vfio-pci (内核通用驱动), UMD 直接 mmap BAR。但 UIO 只能轮询, 不能中断。

**Q: UMD 必须用 C 写吗？**
不必须。Python 通过 ctypes/mmap 可以直接访问 /dev/npu, 你的 pcie_device.py 就是 UMD。

**Q: KMD 和 UMD 的接口是什么？**
KMD 暴露字符设备 `/dev/npu`, UMD 通过 `open()` + `mmap()` + `ioctl()` 访问。
