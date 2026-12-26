"""
NPU 执行器

管理 NPU 上的 kernel 加载、执行和同步。
"""

import numpy as np
import logging
from typing import Optional
from .pcie_device import PCIeDevice
from .npu_memory import NPUMemoryManager

logger = logging.getLogger("NPUExecutor")


class NPUExecutor:
    """
    NPU 执行器。

    职责:
    1. 加载 kernel 到 ITCM
    2. 设置执行参数
    3. 启动 NPU 执行
    4. 等待完成并获取结果

    执行流程:
    ┌──────────────────────────────────────────────────────────────┐
    │  Host                         NPU                          │
    │  ┌────────────┐               ┌──────────────────┐         │
    │  │ copy inputs │ ──DMA──→     │ DTCM (inputs)   │         │
    │  └────────────┘               └──────────────────┘         │
    │  ┌────────────┐               ┌──────────────────┐         │
    │  │ load kernel│ ──DMA──→     │ ITCM (code)     │         │
    │  └────────────┘               └──────────────────┘         │
    │  ┌────────────┐               ┌──────────────────┐         │
    │  │ set PC     │ ──CSR───→    │ PC_START CSR    │         │
    │  └────────────┘               └──────────────────┘         │
    │  ┌────────────┐               ┌──────────────────┐         │
    │  │ release    │ ──CSR───→    │ Core starts     │         │
    │  │ reset      │               │ executing        │         │
    │  └────────────┘               └──────────────────┘         │
    │  ┌────────────┐               ┌──────────────────┐         │
    │  │ poll       │ ←──CSR───    │ STATUS=HALTED   │         │
    │  │ STATUS     │               │                  │         │
    │  └────────────┘               └──────────────────┘         │
    │  ┌────────────┐               ┌──────────────────┐         │
    │  │ copy result│ ←──DMA───    │ DTCM (outputs)  │         │
    │  └────────────┘               └──────────────────┘         │
    └──────────────────────────────────────────────────────────────┘
    """

    def __init__(self, bdf: str = "0000:01:00.0", mode: str = "sim",
                 dtcm_size: int = 32 * 1024):
        self.pcie = PCIeDevice(bdf, mode=mode)
        self.memory = NPUMemoryManager(self.pcie, dtcm_size=dtcm_size)

        # ITCM 基地址
        self.itcm_base = 0x00000000
        self.itcm_size = 8 * 1024  # 8 KB default

        # 结果缓冲区
        self._result_addr = self.memory.alloc_dtcm(4096)

        logger.info(f"NPUExecutor initialized (mode={mode})")

    def load_kernel(self, kernel_elf: bytes, kernel_name: str = "kernel"):
        """
        加载 kernel 到 ITCM。

        Args:
            kernel_elf: 编译好的 RISC-V ELF 二进制
            kernel_name: kernel 名称
        """
        # 1. 将 ELF 写入 ITCM (通过 DMA 或直接写 BAR1)
        itcm_addr = self.itcm_base
        self.memory.copy_h2d_direct(
            np.frombuffer(kernel_elf, dtype=np.uint8),
            itcm_addr,
        )

        logger.info(f"Kernel '{kernel_name}' loaded to ITCM 0x{itcm_addr:X} "
                     f"({len(kernel_elf)} bytes)")

    def execute_gemm(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        执行矩阵乘法: C = A × B

        Args:
            a: [M, K] 输入矩阵
            b: [K, N] 输入矩阵

        Returns:
            c: [M, N] 结果矩阵
        """
        M, K = a.shape
        K2, N = b.shape
        assert K == K2, f"Dimension mismatch: A{K} vs B{K2}"

        # 1. 拷贝输入到 NPU DTCM
        a_addr = self.memory.copy_tensor_to_npu(a)
        b_addr = self.memory.copy_tensor_to_npu(b)

        logger.info(f"GEMM: A[{M},{K}] @ B[{K},{N}] → C[{M},{N}]")
        logger.info(f"  A @ 0x{a_addr:X}, B @ 0x{b_addr:X}")

        # 2. 设置参数并启动
        self.pcie.launch_gemm(
            a_addr=a_addr,
            b_addr=b_addr,
            c_addr=self._result_addr,
            m=M, n=N, k=K,
        )

        # 3. 等待完成
        if not self.pcie.wait_halted(timeout_ms=10000):
            raise RuntimeError("GEMM execution timeout")

        if self.pcie.check_fault():
            raise RuntimeError("GEMM execution fault")

        # 4. 读取结果
        c = self.memory.copy_tensor_from_npu(
            self._result_addr, (M, N), a.dtype
        )

        logger.info(f"GEMM done: {c.shape}")
        return c

    def execute_rms_norm(self, x: np.ndarray, weight: np.ndarray,
                          eps: float = 1e-6) -> np.ndarray:
        """执行 RMS Normalization"""
        # 简化: 实际需要加载 rms_norm kernel
        # 这里展示流程, 实际 kernel 需要通过 Triton Backend 生成
        x_addr = self.memory.copy_tensor_to_npu(x)
        weight_addr = self.memory.copy_tensor_to_npu(weight)

        # 设置参数
        self.pcie.write_bar0(0x18, x_addr)     # PARAM_X
        self.pcie.write_bar0(0x1C, weight_addr)  # PARAM_WEIGHT
        self.pcie.write_bar0(0x20, self._result_addr)  # PARAM_OUT
        self.pcie.write_bar0(0x24, eps)       # PARAM_EPS (float bits)
        self.pcie.write_bar0(0x30, 0x2)       # CMD: RMS_NORM

        self.pcie.release_reset()
        self.pcie.wait_halted()

        result = self.memory.copy_tensor_from_npu(
            self._result_addr, x.shape, x.dtype
        )
        return result

    def execute_flash_attention(self, q: np.ndarray, k: np.ndarray,
                                  v: np.ndarray, scale: float) -> np.ndarray:
        """执行 Flash Attention"""
        q_addr = self.memory.copy_tensor_to_npu(q)
        k_addr = self.memory.copy_tensor_to_npu(k)
        v_addr = self.memory.copy_tensor_to_npu(v)

        self.pcie.write_bar0(0x18, q_addr)
        self.pcie.write_bar0(0x1C, k_addr)
        self.pcie.write_bar0(0x20, v_addr)
        self.pcie.write_bar0(0x24, self._result_addr)
        self.pcie.write_bar0(0x28, int(scale * 0x10000))  # Q8.8 fixed point
        self.pcie.write_bar0(0x30, 0x3)  # CMD: FLASH_ATTN

        self.pcie.release_reset()
        self.pcie.wait_halted()

        result = self.memory.copy_tensor_from_npu(
            self._result_addr, q.shape, q.dtype
        )
        return result

    def synchronize(self):
        """同步: 等待所有 NPU 操作完成"""
        self.pcie.wait_halted()

    def __del__(self):
        logger.info("NPUExecutor cleanup")
