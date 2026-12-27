"""
CoralNPU 统一运行时 (Shared Runtime)

三层框架 (PyTorch / vLLM / Triton) 共享的唯一 runtime 实现。

架构:
┌────────────────────────────────────────────────────────────────┐
│  PyTorch ── privateuse1 ──┐                                   │
│                            ├──→ CoralNPU Runtime (本文件)      │
│  vLLM   ── platform plugin┤      统一的内存管理 + 执行调度     │
│                            │                                   │
│  Triton ── hardware backend┘                                  │
└────────────────────────────────────────────────────────────────┘

所有框架最终都调用本模块的:
  - CoralNPURuntime.alloc()      内存分配
  - CoralNPURuntime.copy_h2d()   Host → Device
  - CoralNPURuntime.copy_d2h()   Device → Host
  - CoralNPURuntime.launch()     启动 kernel
  - CoralNPURuntime.sync()       同步

模式:
  - "sim":  纯 Python 仿真 (无硬件, 无 QEMU) — 单元测试
  - "qemu": QEMU 环境 (Host QEMU ↔ SoC QEMU PCIe) — bringup 集成
  - "hw":   真实硬件 (Host ↔ PCIe NPU SoC) — 生产
"""

import logging
from typing import Optional, Dict, Any

try:
    import numpy as np
except ImportError:
    np = None

logger = logging.getLogger("CoralNPURuntime")


class CoralNPURuntime:
    """
    CoralNPU 统一运行时。

    职责 (唯一实现, 三层共享):
    1. 内存管理: DTCM / DDR 分配
    2. 数据搬运: Host ↔ NPU (DMA 或直接访问)
    3. Kernel 执行: 加载 + 启动 + 同步
    4. 设备管理: 初始化 / 复位 / 状态查询

    三种模式:
    ┌──────────────────────────────────────────────────────────────────┐
    │  "sim"  纯 Python 字典, 不碰 PCIe/DMA/CSR                       │
    │         用途: 快速单元测试, 验证逻辑                              │
    │         环境: 任何有 Python 的机器                                │
    │                                                                  │
    │  "qemu" 走 PCIe BAR mmap + DMA + CSR, 但对端是 QEMU SoC          │
    │         用途: bringup 阶段, 测试完整软件栈                         │
    │         环境: Host QEMU (x86) ↔ SoC QEMU (RISC-V)                │
    │                                                                  │
    │  "hw"   走 PCIe BAR mmap + DMA + CSR, 对端是真实 NPU 硬件         │
    │         用途: 生产环境                                           │
    │         环境: Host (x86) ↔ PCIe NPU SoC                         │
    └──────────────────────────────────────────────────────────────────┘

    关键: "qemu" 和 "hw" 走完全相同的代码路径 (PCIeDevice),
          区别只在于 PCIe 设备是 QEMU 模拟的还是真实的。
          "sim" 模式跳过所有 PCIe/DMA/CSR 代码。
    """

    # ---- 全局单例 ----
    _instance = None

    @classmethod
    def instance(cls, mode: str = "sim") -> "CoralNPURuntime":
        if cls._instance is None:
            cls._instance = cls(mode)
        return cls._instance

    def __init__(self, mode: str = "sim", bdf: str = "0000:01:00.0"):
        self.mode = mode
        self.bdf = bdf

        # 内存布局 (与 CoralNPU memory map 一致)
        self.itcm_base  = 0x00000000   # 指令 TCM (代码)
        self.itcm_size  = 8 * 1024     # 8 KB default
        self.dtcm_base  = 0x00010000   # 数据 TCM
        self.dtcm_size  = 32 * 1024    # 32 KB default
        self.ddr_base   = 0x80000000   # 外部 DDR
        self.ddr_size   = 64 * 1024 * 1024  # 64 MB

        # 分配指针
        self._itcm_ptr = self.itcm_base
        self._dtcm_ptr = self.dtcm_base
        self._ddr_ptr  = self.ddr_base

        # 仿真内存 (sim 模式下替代真实硬件)
        self._sim_memory = {}

        # PCIe 设备 (qemu/hw 模式)
        self._pcie = None

        # qemu 和 hw 都走 PCIe 路径
        if mode in ("qemu", "hw"):
            self._init_pcie()

        logger.info(f"CoralNPURuntime[{mode}] initialized: "
                     f"ITCM={self.itcm_size}B, DTCM={self.dtcm_size}B, "
                     f"DDR={self.ddr_size}B")

    # ================================================================
    # 初始化
    # ================================================================

    def _init_pcie(self):
        """PCIe 初始化 (qemu/hw 共用)"""
        from pcie_device import PCIeDevice
        # qemu 模式: QEMU SoC 的 PCIe 设备可能用 pci-stub 而非 uio
        pcie_mode = "qemu" if self.mode == "qemu" else "hw"
        self._pcie = PCIeDevice(self.bdf, mode=pcie_mode)
        # 释放 clock gate + reset
        self._pcie.write_bar0(0x00, 0x00)
        logger.info(f"PCIe device initialized (mode={pcie_mode})")

    def init_device(self):
        """初始化 NPU 设备 (CSR 复位流程)"""
        if self.mode in ("qemu", "hw"):
            self._pcie.write_bar0(0x00, 0x00)  # RESET_CONTROL: CLOCK_GATE=0, RESET=0
        logger.info("Device initialized")

    # ================================================================
    # 内存管理 (三层共享)
    # ================================================================

    def alloc_itcm(self, size: int) -> int:
        """分配指令内存 (加载 kernel 代码)"""
        addr = self._itcm_ptr
        self._itcm_ptr += size
        if self._itcm_ptr > self.itcm_base + self.itcm_size:
            raise MemoryError(f"ITCM full: need {size}B")
        logger.debug(f"ITCM alloc: 0x{addr:X} ({size}B)")
        return addr

    def alloc_dtcm(self, size: int, alignment: int = 4) -> int:
        """分配数据内存 (activations, KV cache tiles)"""
        aligned = (self._dtcm_ptr + alignment - 1) & ~(alignment - 1)
        if aligned + size > self.dtcm_base + self.dtcm_size:
            raise MemoryError(f"DTCM full: need {size}B at 0x{aligned:X}")
        addr = aligned
        self._dtcm_ptr = aligned + size
        logger.debug(f"DTCM alloc: 0x{addr:X} ({size}B)")
        return addr

    def alloc_ddr(self, size: int, alignment: int = 4096) -> int:
        """分配 DDR 内存 (模型权重, 大 buffer)"""
        aligned = (self._ddr_ptr + alignment - 1) & ~(alignment - 1)
        if aligned + size > self.ddr_base + self.ddr_size:
            raise MemoryError(f"DDR full: need {size}B at 0x{aligned:X}")
        addr = aligned
        self._ddr_ptr = aligned + size
        logger.debug(f"DDR alloc: 0x{addr:X} ({size}B)")
        return addr

    def free_all(self):
        """释放所有内存 (简化: 重置指针)"""
        self._itcm_ptr = self.itcm_base
        self._dtcm_ptr = self.dtcm_base
        self._ddr_ptr  = self.ddr_base
        self._sim_memory.clear()

    # ================================================================
    # 数据搬运 (三层共享)
    # ================================================================

    def copy_h2d(self, host_data, npu_addr: int):
        """
        Host → Device 拷贝。

        sim 模式: 直接写入仿真内存字典
        qemu/hw:  编程 DMA 描述符 + doorbell (走 PCIeDevice)

        Args:
            host_data: numpy array 或 bytes
        """
        if self.mode == "sim":
            if np is not None and isinstance(host_data, np.ndarray):
                self._sim_memory[npu_addr] = host_data.copy()
            else:
                self._sim_memory[npu_addr] = bytes(host_data)
        else:
            nbytes = host_data.nbytes if hasattr(host_data, 'nbytes') else len(host_data)
            self._pcie.write_dma_descriptor(
                index=0,
                src_addr=self._host_phys(host_data),
                dst_addr=npu_addr,
                length=nbytes,
                direction="H2D",
            )
            self._pcie.ring_doorbell()
            self._pcie.wait_dma()

    def copy_d2h(self, npu_addr: int, host_shape, dtype):
        """
        Device → Host 拷贝。

        sim 模式: 从仿真内存字典读取
        qemu/hw:  DMA 描述符 + doorbell

        Returns:
            Host 上的 numpy 数组 (或 bytes)
        """
        if np is not None:
            size = int(np.prod(host_shape)) * np.dtype(dtype).itemsize
            result = np.empty(host_shape, dtype=dtype)
        else:
            size = 1
            for s in host_shape:
                size *= s
            result = None

        if self.mode == "sim":
            data = self._sim_memory.pop(npu_addr)
            if np is not None:
                return data.reshape(host_shape) if hasattr(data, 'reshape') else data
            return data
        else:
            if np is not None:
                self._pcie.write_dma_descriptor(
                    index=1,
                    src_addr=npu_addr,
                    dst_addr=self._host_phys(result),
                    length=size,
                    direction="D2H",
                )
                self._pcie.ring_doorbell()
                self._pcie.wait_dma()
            return result

    def copy_tensor_to_npu(self, tensor, region: str = "dtcm") -> int:
        """
        便捷接口: 分配内存 + 拷贝数据。

        Returns:
            NPU 地址
        """
        nbytes = tensor.nbytes if hasattr(tensor, 'nbytes') else len(tensor)
        if region == "ddr":
            addr = self.alloc_ddr(nbytes)
        else:
            addr = self.alloc_dtcm(nbytes)
        self.copy_h2d(tensor, addr)
        return addr

    def copy_tensor_from_npu(self, npu_addr: int, shape, dtype,
                              region: str = "dtcm"):
        """便捷接口: 拷贝数据 + 释放内存"""
        result = self.copy_d2h(npu_addr, shape, dtype)
        return result

    # ================================================================
    # Kernel 执行 (三层共享)
    # ================================================================

    def load_kernel(self, kernel_elf: bytes) -> int:
        """
        加载 kernel 到 ITCM。

        Returns:
            ITCM 中的入口地址
        """
        addr = self.alloc_itcm(len(kernel_elf))
        if np is not None:
            self.copy_h2d(np.frombuffer(kernel_elf, dtype=np.uint8), addr)
        else:
            self.copy_h2d(kernel_elf, addr)
        logger.info(f"Kernel loaded: {len(kernel_elf)}B @ 0x{addr:X}")
        return addr

    def launch_kernel(self, entry_addr: int, params: Dict[str, Any]):
        """
        启动 kernel 执行。

        Args:
            entry_addr: ITCM 入口地址
            params: kernel 参数 (写入 DTCM 或 CSR)
        """
        if self.mode in ("qemu", "hw"):
            # 设置参数寄存器
            for i, (key, value) in enumerate(params.items()):
                self._pcie.write_bar0(0x18 + i * 4, value)
            # 设置 PC_START
            self._pcie.write_bar0(0x04, entry_addr)
            # 释放 reset 启动
            self._pcie.write_bar0(0x00, 0x00)
        logger.info(f"Kernel launched @ 0x{entry_addr:X}, params={list(params.keys())}")

    def sync(self, timeout_ms: int = 10000) -> bool:
        """等待执行完成"""
        if self.mode in ("qemu", "hw"):
            return self._pcie.wait_halted(timeout_ms)
        return True  # sim 模式同步执行

    def execute(self, kernel_elf: bytes, inputs: Dict[str, Any],
                outputs: Dict[str, tuple], region: str = "dtcm") -> Dict[str, Any]:
        """
        完整执行流程: 加载 → 拷贝输入 → 启动 → 同步 → 拷贝输出

        Args:
            kernel_elf: 编译好的 kernel
            inputs: {name: numpy_array} 输入数据
            outputs: {name: (shape, dtype)} 输出规格

        Returns:
            {name: numpy_array} 输出数据
        """
        # 1. 加载 kernel
        entry = self.load_kernel(kernel_elf)

        # 2. 拷贝输入到 NPU
        npu_params = {}
        for name, data in inputs.items():
            addr = self.copy_tensor_to_npu(data, region)
            npu_params[name] = addr

        # 3. 启动
        self.launch_kernel(entry, npu_params)

        # 4. 同步
        self.sync()

        # 5. 拷贝输出
        results = {}
        for name, (shape, dtype) in outputs.items():
            if np is not None:
                out_size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            else:
                out_size = 1
                for s in shape:
                    out_size *= s
            out_addr = self.alloc_dtcm(out_size)
            results[name] = self.copy_tensor_from_npu(out_addr, shape, dtype, region)

        return results

    # ================================================================
    # 设备查询 (三层共享)
    # ================================================================

    def get_device_name(self) -> str:
        return "coralnpu"

    def get_total_memory(self) -> int:
        return self.dtcm_size + self.ddr_size

    def get_free_memory(self) -> int:
        dtcm_used = self._dtcm_ptr - self.dtcm_base
        ddr_used  = self._ddr_ptr - self.ddr_base
        return (self.dtcm_size - dtcm_used) + (self.ddr_size - ddr_used)

    def dump_status(self):
        """打印运行时状态"""
        print(f"  Device: {self.get_device_name()} (mode={self.mode})")
        print(f"  ITCM: {self._itcm_ptr - self.itcm_base}/{self.itcm_size} B used")
        print(f"  DTCM: {self._dtcm_ptr - self.dtcm_base}/{self.dtcm_size} B used")
        print(f"  DDR:  {self._ddr_ptr - self.ddr_base}/{self.ddr_size} B used")

    # ================================================================
    # 内部工具
    # ================================================================

    def _host_phys(self, data) -> int:
        """Host 虚拟地址 → 物理地址 (qemu/hw 模式需要 IOMMU)"""
        if hasattr(data, 'ctypes'):
            return data.ctypes.data
        return id(data)
