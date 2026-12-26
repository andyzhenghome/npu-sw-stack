"""
NPU 内存管理

管理 Host ↔ NPU 之间的内存分配和数据搬运。
"""

import numpy as np
import logging
from typing import Dict, Optional
from .pcie_device import PCIeDevice

logger = logging.getLogger("NPUMemory")


class NPUMemoryManager:
    """
    NPU 内存管理器。

    内存层次:
    ┌─────────────────────────────────────────────────────────────┐
    │  Host DDR (x86)                                            │
    │  ┌─────────────────────────────────────────────────────┐   │
    │  │  PyTorch Tensor, Model Weights, KV Cache            │   │
    │  └─────────────────────────────────────────────────────┘   │
    │           │ PCIe DMA (BAR2)                                │
    │           ▼                                                │
    │  NPU External DDR (BAR3, 64MB window)                     │
    │  ┌─────────────────────────────────────────────────────┐   │
    │  │  Model Weights (驻留), Intermediate Results          │   │
    │  └─────────────────────────────────────────────────────┘   │
    │           │ DMA / AXI Master                               │
    │           ▼                                                │
    │  NPU DTCM (BAR1, 32KB-1MB)                                │
    │  ┌─────────────────────────────────────────────────────┐   │
    │  │  Activation Buffers, KV Cache tiles, Scratch        │   │
    │  └─────────────────────────────────────────────────────┘   │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, pcie: PCIeDevice, dtcm_size: int = 32 * 1024):
        self.pcie = pcie
        self.dtcm_size = dtcm_size
        self.dtcm_base = 0x10000       # DTCM 起始地址
        self.dtcm_alloc_ptr = 0x10000   # 当前分配指针
        self.npu_ddr_base = 0x80000000  # NPU DDR 起始地址
        self.npu_ddr_size = 64 * 1024 * 1024  # 64 MB
        self.npu_ddr_alloc_ptr = self.npu_ddr_base

        # 内存池记录
        self.allocations: Dict[int, dict] = {}

        logger.info(f"NPUMemoryManager: DTCM={dtcm_size}B, DDR={self.npu_ddr_size}B")

    def alloc_dtcm(self, size: int, alignment: int = 4) -> int:
        """
        在 DTCM 中分配内存。

        Args:
            size: 分配大小 (bytes)
            alignment: 对齐要求

        Returns:
            DTCM 地址
        """
        # 对齐
        aligned_ptr = (self.dtcm_alloc_ptr + alignment - 1) & ~(alignment - 1)

        if aligned_ptr + size > self.dtcm_base + self.dtcm_size:
            raise MemoryError(
                f"DTCM full: need {size}B at 0x{aligned_ptr:X}, "
                f"available {self.dtcm_base + self.dtcm_size - aligned_ptr}B"
            )

        addr = aligned_ptr
        self.dtcm_alloc_ptr = aligned_ptr + size

        self.allocations[addr] = {
            "type": "dtcm",
            "size": size,
            "addr": addr,
        }

        logger.debug(f"DTCM alloc: 0x{addr:X} ({size}B)")
        return addr

    def alloc_npu_ddr(self, size: int, alignment: int = 4096) -> int:
        """
        在 NPU DDR 中分配内存 (用于权重存储)。

        Args:
            size: 分配大小
            alignment: 对齐要求 (DDR page 通常 4KB)

        Returns:
            NPU DDR 地址
        """
        aligned_ptr = (self.npu_ddr_alloc_ptr + alignment - 1) & ~(alignment - 1)

        if aligned_ptr + size > self.npu_ddr_base + self.npu_ddr_size:
            raise MemoryError("NPU DDR full")

        addr = aligned_ptr
        self.npu_ddr_alloc_ptr = aligned_ptr + size

        self.allocations[addr] = {
            "type": "npu_ddr",
            "size": size,
            "addr": addr,
        }

        logger.debug(f"NPU DDR alloc: 0x{addr:X} ({size}B)")
        return addr

    def copy_h2d(self, host_data: np.ndarray, npu_addr: int):
        """
        Host → NPU DMA 传输。

        流程:
        1. 将 host 数据写入 DMA buffer
        2. 配置 DMA 描述符 (src=host, dst=npu, length)
        3. 触发 doorbell
        4. 等待完成
        """
        length = host_data.nbytes

        # 写入 DMA 描述符
        self.pcie.write_dma_descriptor(
            index=0,
            src_addr=self.pcie.host_virt_to_phys(
                host_data.ctypes.data
            ),
            dst_addr=npu_addr,
            length=length,
            direction="H2D",
        )

        # 触发 DMA
        self.pcie.ring_doorbell()

        # 等待完成
        if not self.pcie.wait_dma():
            raise RuntimeError("DMA H2D timeout")

        logger.debug(f"H2D: {length}B → 0x{npu_addr:X}")

    def copy_d2h(self, npu_addr: int, host_data: np.ndarray):
        """
        NPU → Host DMA 传输。
        """
        length = host_data.nbytes

        self.pcie.write_dma_descriptor(
            index=1,
            src_addr=npu_addr,
            dst_addr=self.pcie.host_virt_to_phys(
                host_data.ctypes.data
            ),
            length=length,
            direction="D2H",
        )

        self.pcie.ring_doorbell()

        if not self.pcie.wait_dma():
            raise RuntimeError("DMA D2H timeout")

        logger.debug(f"D2H: 0x{npu_addr:X} → {length}B")

    def copy_h2d_direct(self, host_data: np.ndarray, npu_addr: int):
        """
        直接写入 (仿真模式: 直接写 BAR1)。

        硬件模式下使用 DMA, 仿真模式下直接写内存。
        """
        if self.pcie.mode == "sim":
            # 仿真: 直接写 BAR1 (DTCM)
            offset = npu_addr - self.dtcm_base
            self.pcie.write_bar1(offset, host_data.tobytes())
        else:
            self.copy_h2d(host_data, npu_addr)

    def copy_d2h_direct(self, npu_addr: int, host_data: np.ndarray) -> np.ndarray:
        """直接读取 (仿真模式)"""
        if self.pcie.mode == "sim":
            offset = npu_addr - self.dtcm_base
            raw = self.pcie.read_bar1(offset, host_data.nbytes)
            return np.frombuffer(raw, dtype=host_data.dtype).reshape(host_data.shape)
        else:
            self.copy_d2h(npu_addr, host_data)
            return host_data

    def copy_tensor_to_npu(self, tensor: np.ndarray) -> int:
        """
        将 numpy tensor 拷贝到 NPU, 返回 NPU 地址。
        """
        addr = self.alloc_dtcm(tensor.nbytes)
        self.copy_h2d_direct(tensor, addr)
        return addr

    def copy_tensor_from_npu(self, npu_addr: int, shape, dtype) -> np.ndarray:
        """从 NPU 拷贝 tensor 到 Host。"""
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        host_buf = np.empty(shape, dtype=dtype)
        return self.copy_d2h_direct(npu_addr, host_buf)

    def free(self, addr: int):
        """释放内存 (简化: 标记为 free)"""
        if addr in self.allocations:
            del self.allocations[addr]
            logger.debug(f"Free: 0x{addr:X}")

    def dump_status(self):
        """打印内存状态"""
        dtcm_used = sum(a["size"] for a in self.allocations.values() if a["type"] == "dtcm")
        ddr_used = sum(a["size"] for a in self.allocations.values() if a["type"] == "npu_ddr")
        print(f"DTCM: {dtcm_used}/{self.dtcm_size} B used")
        print(f"NPU DDR: {ddr_used}/{self.npu_ddr_size} B used")
