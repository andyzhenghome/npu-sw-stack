"""
PCIe 设备抽象层

通过 /sys/bus/pci/ 和 /dev/uio* 与 CoralNPU PCIe 设备通信。
在仿真模式下，使用 CoralNPU 仿真器替代真实 PCIe 访问。
"""

import mmap
import os
import struct
import time
import logging
from typing import Optional, Dict

logger = logging.getLogger("PCIeDevice")


class PCIeDevice:
    """
    PCIe 设备抽象。

    支持两种模式:
    - "hw":  真实硬件 (UIO/vfio-pci 驱动映射 BAR)
    - "qemu": QEMU 模拟硬件 (QEMU SoC 的 PCIe 设备)

    BAR 布局:
    ┌──────────┬──────────┬──────────────┬──────────────┐
    │   BAR0   │   BAR1   │     BAR2     │     BAR3     │
    │  4 KB    │  1 MB    │    4 KB      │   64 MB      │
    │  CSR     │  DTCM    │  DMA Ring    │  External    │
    │  Regs    │  MMIO    │              │  Memory      │
    └──────────┴──────────┴──────────────┴──────────────┘
    """

    # CSR 寄存器偏移 (BAR0)
    RESET_CONTROL  = 0x00  # R/W: bit0=RESET, bit1=CLOCK_GATE
    PC_START       = 0x04  # R/W: 启动地址
    STATUS         = 0x08  # R:   bit0=HALTED, bit1=FAULT
    DMA_DOORBELL   = 0x10  # W:  触发 DMA
    DMA_STATUS    = 0x14  # R:  DMA 状态
    PARAM_A_ADDR   = 0x18  # R/W: GEMM A 地址
    PARAM_B_ADDR   = 0x1C  # R/W: GEMM B 地址
    PARAM_C_ADDR   = 0x20  # R/W: GEMM C 地址
    PARAM_M        = 0x24  # R/W: M 维度
    PARAM_N        = 0x28  # R/W: N 维度
    PARAM_K        = 0x2C  # R/W: K 维度
    CMD_LAUNCH     = 0x30  # W: 启动计算

    def __init__(self, bdf: str = "0000:01:00.0", mode: str = "sim"):
        """
        Args:
            bdf: PCIe Bus:Device.Function (如 "0000:01:00.0")
            mode: "hw" 真实硬件, "qemu" QEMU 模拟, "sim" 纯内存模拟
        """
        self.bdf = bdf
        self.mode = mode
        self.sysfs_path = f"/sys/bus/pci/devices/{bdf}"
        self.bars: Dict[int, mmap.mmap] = {}

        if mode == "hw":
            self._init_hw()
        elif mode == "qemu":
            self._init_qemu()
        else:
            self._init_sim()

    def _init_hw(self):
        """初始化真实 PCIe 硬件 (UIO/vfio-pci)"""
        logger.info(f"Initializing PCIe device {self.bdf} (HW mode)")

        # 1. 读取 PCIe 配置空间
        with open(f"{self.sysfs_path}/vendor", "r") as f:
            vendor_id = f.read().strip()
        with open(f"{self.sysfs_path}/device", "r") as f:
            device_id = f.read().strip()
        logger.info(f"Vendor: 0x{vendor_id}, Device: 0x{device_id}")

        # 2. 启用 BAR (通过 UIO 驱动)
        uio_dev = self._find_uio_device()
        if uio_dev is None:
            raise RuntimeError(
                "No UIO device found. "
                "Load uio_pci_generic or vfio-pci driver."
            )

        # 3. 映射 BAR
        for bar_idx in range(4):
            bar_fd = os.open(f"/dev/uio{bar_idx}", os.O_RDWR)
            self.bars[bar_idx] = mmap.mmap(bar_fd, self._get_bar_size(bar_idx))
            os.close(bar_fd)

        logger.info(f"Mapped {len(self.bars)} BARs (UIO)")

    def _init_qemu(self):
        """
        初始化 QEMU 模拟 PCIe 设备。

        QEMU SoC 的 PCIe 设备与真实硬件的区别:
        1. QEMU 可能用 pci-stub 而非 uio → 用 /dev/mem 或 sysfs resource
        2. DMA 在 QEMU 内是进程内内存拷贝 (对上层透明)
        3. BAR 映射方式相同 (mmap), 但驱动绑定不同

        QEMU PCIe 设备通常通过以下方式访问:
        - sysfs resource: /sys/bus/pci/devices/{bdf}/resource{0-3}
        - 或 QEMU 的 ivshmem/vhost-user 设备
        """
        logger.info(f"Initializing PCIe device {self.bdf} (QEMU mode)")

        # 1. 读取 PCIe 配置空间 (QEMU 也通过 sysfs 暴露)
        try:
            with open(f"{self.sysfs_path}/vendor", "r") as f:
                vendor_id = f.read().strip()
            with open(f"{self.sysfs_path}/device", "r") as f:
                device_id = f.read().strip()
            logger.info(f"Vendor: 0x{vendor_id}, Device: 0x{device_id}")
        except FileNotFoundError:
            logger.warning(
                f"sysfs not found for {self.bdf}, "
                "ensure QEMU SoC PCIe device is visible on host"
            )

        # 2. 映射 BAR
        # QEMU 方式 1: sysfs resource (需要 root 或正确权限)
        # QEMU 方式 2: /dev/mem 直接映射物理地址
        # QEMU 方式 3: QEMU 的 ivshmem (共享内存)

        for bar_idx in range(4):
            resource_path = f"{self.sysfs_path}/resource{bar_idx}"
            try:
                # 尝试 sysfs resource
                with open(resource_path, "r+b") as f:
                    bar_data = f.read(self._get_bar_size(bar_idx))
                    self.bars[bar_idx] = bytearray(bar_data)
                logger.debug(f"BAR{bar_idx} mapped via sysfs resource")
            except (FileNotFoundError, PermissionError):
                # 回退: 模拟 BAR (QEMU 环境未正确配置时)
                bar_size = self._get_bar_size(bar_idx)
                self.bars[bar_idx] = bytearray(bar_size)
                logger.warning(
                    f"BAR{bar_idx}: sysfs resource unavailable, "
                    f"using simulated BAR ({bar_size}B). "
                    f"Configure QEMU with -device ddrambar or similar."
                )

        logger.info(f"QEMU PCIe device initialized: {len(self.bars)} BARs")

    def _init_sim(self):
        """初始化仿真模式"""
        logger.info(f"PCIe device {self.bdf} (SIM mode)")
        # 仿真模式: 使用内存模拟 BAR
        for bar_idx, size in enumerate([4096, 1024*1024, 4096, 64*1024*1024]):
            self.bars[bar_idx] = bytearray(size)

    def _find_uio_device(self) -> Optional[str]:
        """查找 UIO 设备"""
        for i in range(8):
            path = f"/sys/class/uio/uio{i}/dev"
            if os.path.exists(path):
                # 验证是我们的 PCIe 设备
                return f"uio{i}"
        return None

    def _get_bar_size(self, bar_idx: int) -> int:
        """读取 BAR 大小"""
        with open(f"{self.sysfs_path}/resource{bar_idx}", "r") as f:
            return int(f.read().strip(), 16)

    # ---- BAR 读写接口 ----

    def read_bar0(self, offset: int, size: int = 4) -> int:
        """读取 BAR0 (CSR) 寄存器"""
        addr = offset
        data = struct.unpack_from("<I", self.bars[0], addr)[0]
        return data

    def write_bar0(self, offset: int, value: int, size: int = 4):
        """写入 BAR0 (CSR) 寄存器"""
        struct.pack_into("<I", self.bars[0], offset, value & 0xFFFFFFFF)

    def read_bar1(self, offset: int, size: int = 4) -> bytes:
        """读取 BAR1 (DTCM) 数据"""
        return bytes(self.bars[1][offset:offset + size])

    def write_bar1(self, offset: int, data: bytes):
        """写入 BAR1 (DTCM) 数据"""
        self.bars[1][offset:offset + len(data)] = data

    def read_bar2(self, offset: int, size: int = 4) -> int:
        """读取 BAR2 (DMA Ring)"""
        return struct.unpack_from("<I", self.bars[2], offset)[0]

    def write_bar2(self, offset: int, value: int):
        """写入 BAR2 (DMA Ring)"""
        struct.pack_into("<I", self.bars[2], offset, value)

    # ---- CSR 控制接口 ----

    def reset(self):
        """复位 NPU"""
        self.write_bar0(self.RESET_CONTROL, 0x1)  # RESET=1
        time.sleep(0.001)

    def release_reset(self):
        """释放复位"""
        self.write_bar0(self.RESET_CONTROL, 0x0)  # RESET=0, CLOCK_GATE=0

    def set_pc_start(self, addr: int):
        """设置启动地址"""
        self.write_bar0(self.PC_START, addr)

    def wait_halted(self, timeout_ms: int = 10000) -> bool:
        """等待 NPU 执行完成"""
        deadline = time.time() + timeout_ms / 1000.0
        while time.time() < deadline:
            status = self.read_bar0(self.STATUS)
            if status & 0x1:  # HALTED
                return True
            time.sleep(0.0001)
        return False  # timeout

    def check_fault(self) -> bool:
        """检查是否有 fault"""
        return bool(self.read_bar0(self.STATUS) & 0x2)

    # ---- DMA 接口 ----

    def write_dma_descriptor(self, index: int, src_addr: int, dst_addr: int,
                              length: int, direction: str = "H2D"):
        """
        写入 DMA 描述符。

        DMA 描述符格式 (16 bytes):
        ┌──────────────────────────────────────────────────────┐
        │ src_addr [31:0]  │ dst_addr [31:0]                 │
        │ length  [31:0]   │ flags [31:0]                    │
        └──────────────────────────────────────────────────────┘
        """
        desc_offset = index * 16
        flags = 0x1 if direction == "H2D" else 0x2
        struct.pack_into("<IIII", self.bars[2], desc_offset,
                         src_addr, dst_addr, length, flags)

    def ring_doorbell(self):
        """触发 DMA"""
        self.write_bar0(self.DMA_DOORBELL, 0x1)

    def wait_dma(self, timeout_ms: int = 5000) -> bool:
        """等待 DMA 完成"""
        deadline = time.time() + timeout_ms / 1000.0
        while time.time() < deadline:
            status = self.read_bar0(self.DMA_STATUS)
            if status & 0x1:  # DMA done
                return True
            time.sleep(0.0001)
        return False

    # ---- GEMM 执行接口 ----

    def launch_gemm(self, a_addr: int, b_addr: int, c_addr: int,
                     m: int, n: int, k: int):
        """启动 GEMM 计算"""
        self.write_bar0(self.PARAM_A_ADDR, a_addr)
        self.write_bar0(self.PARAM_B_ADDR, b_addr)
        self.write_bar0(self.PARAM_C_ADDR, c_addr)
        self.write_bar0(self.PARAM_M, m)
        self.write_bar0(self.PARAM_N, n)
        self.write_bar0(self.PARAM_K, k)
        self.write_bar0(self.CMD_LAUNCH, 0x1)  # 启动

    def execute_gemm(self, a_addr, b_addr, c_addr, m, n, k) -> bool:
        """完整的 GEMM 执行流程"""
        self.launch_gemm(a_addr, b_addr, c_addr, m, n, k)
        return self.wait_halted()

    # ---- 内存管理 ----

    def alloc_dma_buffer(self, size: int) -> int:
        """分配 DMA buffer (简化实现)"""
        # 实际: 使用 IOMMU 映射或固定 DMA pool
        return 0x80000000 + (hash(str(size)) & 0x7FFFFFFF)

    def host_virt_to_phys(self, virt_addr: int) -> int:
        """虚拟地址 → 物理地址 (需要 IOMMU 或固定映射)"""
        # 简化: 假设 DMA buffer 区域直接映射
        return virt_addr

    def __del__(self):
        for bar in self.bars.values():
            if isinstance(bar, mmap.mmap):
                bar.close()
