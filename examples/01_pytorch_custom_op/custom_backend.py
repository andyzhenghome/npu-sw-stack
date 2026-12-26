"""
CoralNPU 仿真运行时 (Simulation Runtime)

在仿真模式下替代 PCIe Runtime，使用 CoralNPU Verilator 仿真器。
在硬件模式下，使用 PCIe Runtime 连接真实 NPU SoC。
"""

import numpy as np
from typing import Optional


class CoralNPUSimRuntime:
    """
    CoralNPU 仿真运行时。

    通过 coralnpu_v2_sim_pybind 与 Verilator 仿真器交互。
    仿真模式下，数据搬运通过仿真器内存直接访问完成。
    """

    def __init__(self):
        # 仿真器初始化 (实际使用时通过 pybind 加载)
        # self.sim = coralnpu_v2_sim.CoralNPUV2Simulator()
        self.initialized = False
        self._memory_regions = {}

        print("[CoralNPUSimRuntime] Initialized (simulation mode)")

    def _ensure_init(self):
        if not self.initialized:
            self._init_simulator()
            self.initialized = True

    def _init_simulator(self):
        """初始化 CoralNPU 仿真器"""
        try:
            import coralnpu_v2_sim_pybind
            from coralnpu_sim_utils import CoralNPUV2Simulator

            self.sim = CoralNPUV2Simulator()
            print("[CoralNPUSimRuntime] Simulator loaded via pybind")
        except ImportError:
            print("[CoralNPUSimRuntime] WARNING: pybind not available, using mock mode")
            self.sim = None

    def copy_to_npu(self, tensor: np.ndarray) -> int:
        """
        将 Host 数据拷贝到 NPU DTCM。

        Returns:
            NPU DTCM 中的地址偏移
        """
        self._ensure_init()
        addr = self._allocate_dtcm(len(tensor))
        if self.sim:
            self.sim.write_memory(addr, tensor.view(np.uint8))
        else:
            # Mock 模式: 直接存储
            self._memory_regions[addr] = tensor.copy()
        return addr

    def copy_from_npu(self, npu_addr: int, shape=None, dtype=np.float32) -> np.ndarray:
        """
        从 NPU DTCM 拷贝数据到 Host。

        Returns:
            Host 上的 numpy 数组
        """
        self._ensure_init()
        if self.sim:
            data = self.sim.read_memory(npu_addr, int(np.prod(shape)) * np.dtype(dtype).itemsize if shape else 0)
            return data.view(dtype).reshape(shape) if shape else data.view(dtype)
        else:
            # Mock 模式
            return self._memory_regions.pop(npu_addr).copy()

    def _allocate_dtcm(self, size: int) -> int:
        """在 DTCM 中分配内存 (简化实现)"""
        addr = 0x10000 + len(self._memory_regions) * 4096
        if addr + size > 0x80000:  # 32KB DTCM limit
            raise MemoryError("DTCM full, need larger DTCM or memory management")
        return addr

    def execute_matmul(self, a_addr: int, b_addr: int,
                       m: int = None, n: int = None, k: int = None) -> int:
        """
        在 NPU 上执行矩阵乘法。

        实际实现: 生成 RISC-V 程序 → 加载到 ITCM → 执行 → 结果存到 DTCM
        """
        self._ensure_init()
        # 获取矩阵维度
        if m is None or n is None or k is None:
            # 从 tensor shape 推断 (简化)
            m, k = 128, 128
            n, k = 128, k

        # 生成 RISC-V GEMM 程序
        program = self._generate_gemm_program(m, n, k, a_addr, b_addr)

        # 加载程序并执行
        result_addr = self._run_program(program)
        return result_addr

    def execute_rms_norm(self, x_addr: int, weight_addr: int, eps: float) -> int:
        """在 NPU 上执行 RMS Normalization"""
        self._ensure_init()
        program = self._generate_rms_norm_program(x_addr, weight_addr, eps)
        return self._run_program(program)

    def execute_flash_attn(self, q_addr: int, k_addr: int, v_addr: int, scale: float) -> int:
        """在 NPU 上执行 Flash Attention"""
        self._ensure_init()
        program = self._generate_flash_attn_program(q_addr, k_addr, v_addr, scale)
        return self._run_program(program)

    def _generate_gemm_program(self, m, n, k, a_addr, b_addr) -> bytes:
        """
        生成 RISC-V GEMM 程序。

        实际实现: 调用 Triton Backend 生成 RVV + VME 指令序列。
        这里简化为伪代码描述。
        """
        # 伪代码: GEMM via VME (Vector Matrix Extension)
        program = f"""
        # GEMM: C[M,N] = A[M,K] × B[K,N]
        # 使用 VME 矩阵引擎

        # 配置矩阵类型 (FP32)
        msetmtypei 0x0  # FP32, row-major
        msettn {m}
        msettm {n}
        msettk {k}

        # 加载 A tile 到 mt0
        mload mt0, a_addr, {m}, {k}

        # 加载 B tile 到 mt1
        mload mt1, b_addr, {k}, {n}

        # 矩阵乘加: mt2 = mt0 × mt1
        zvt.macc vt0, mt0, mt1

        # 存储结果到 C
        mstore c_addr, mt2, {m}, {n}
        mpause
        """
        # 实际: 编译为 RISC-V 机器码
        return program.encode()

    def _generate_rms_norm_program(self, x_addr, weight_addr, eps) -> bytes:
        """生成 RMS Normalization RISC-V 程序"""
        program = f"""
        # RMSNorm: y = x / sqrt(mean(x^2) + eps) * weight
        # 使用 RVV 向量指令

        # 加载 x
        vle32.v v0, (x_addr)
        # 计算 x^2
        vfmul.vv v1, v0, v0
        # 归约求和
        vfredsum.vs v2, v1, v0
        # 除以 N, 加 eps, 开方
        # ... (标量运算)
        # 归一化
        vfmul.vv v3, v0, v4  # v4 = 1/sqrt(mean+eps)
        # 乘以 weight
        vle32.v v5, (weight_addr)
        vfmul.vv v6, v3, v5
        # 存储
        vse32.v v6, (y_addr)
        mpause
        """
        return program.encode()

    def _generate_flash_attn_program(self, q_addr, k_addr, v_addr, scale) -> bytes:
        """生成 Flash Attention RISC-V 程序"""
        program = f"""
        # Flash Attention: softmax(QK^T * scale) V
        # 1. Q × K^T (GEMM)
        msetmtypei 0x0
        msettn {1}
        msettm {1}
        msettk {1}
        mload mt0, (q_addr)
        mload mt1, (k_addr)
        zvt.macc vt0, mt0, mt1
        # 2. × scale
        # 3. Softmax (向量)
        # 4. × V (GEMM)
        mload mt2, (v_addr)
        zvt.macc vt1, vt0, mt2
        # 5. 存储
        mstore (y_addr), vt1
        mpause
        """
        return program.encode()

    def _run_program(self, program: bytes) -> int:
        """
        在仿真器上运行程序。

        实际流程:
        1. 编译 RISC-V 程序为 ELF
        2. 加载 ELF 到 ITCM
        3. 设置 PC_START CSR
        4. 释放 reset
        5. 等待 HALTED
        6. 读取结果
        """
        self._ensure_init()
        if self.sim:
            # 实际仿真器调用
            # self.sim.load_program(elf_path)
            # self.sim.run()
            # self.sim.wait()
            pass
        else:
            # Mock 模式: 直接执行
            pass

        # 返回结果地址
        return 0x10000 + 0x3000  # 固定结果地址


class CoralNPUHWRuntime:
    """
    CoralNPU 硬件运行时 (PCIe)。

    通过 PCIe BAR 与真实 NPU SoC 通信。
    """

    def __init__(self, bdf="0000:01:00.0"):
        from pcie_device import PCIeDevice
        self.pcie = PCIeDevice(bdf)
        self._init_npu()
        print(f"[CoralNPUHWRuntime] Connected to NPU at {bdf}")

    def _init_npu(self):
        """初始化 NPU 硬件"""
        # 1. 释放 clock gate
        self.pcie.write_bar0(0x00, 0x00)  # CLOCK_GATE = 0
        # 2. 释放 reset
        self.pcie.write_bar0(0x00, 0x00)  # RESET = 0
        # 3. 等待就绪
        import time
        time.sleep(0.01)

    def copy_to_npu(self, tensor: np.ndarray) -> int:
        """DMA: Host → NPU DTCM"""
        import mmap
        # 分配 DMA buffer
        dma_addr = self.pcie.alloc_dma_buffer(len(tensor))
        # 写入 DMA 描述符
        self.pcie.write_dma_descriptor(
            src_addr=self.pcie.host_virt_to_phys(tensor.ctypes.data),
            dst_addr=0x10000 + dma_addr,  # NPU DTCM
            length=len(tensor),
            direction="H2D"
        )
        # 触发 doorbell
        self.pcie.ring_doorbell()
        # 等待完成
        self.pcie.wait_dma()
        return 0x10000 + dma_addr

    def copy_from_npu(self, npu_addr, shape, dtype=np.float32):
        """DMA: NPU → Host"""
        dma_addr = self.pcie.alloc_dma_buffer(np.prod(shape) * np.dtype(dtype).itemsize)
        self.pcie.write_dma_descriptor(
            src_addr=npu_addr,
            dst_addr=self.pcie.host_virt_to_phys(dma_buffer),
            length=...,
            direction="D2H"
        )
        self.pcie.ring_doorbell()
        self.pcie.wait_dma()
        return dma_buffer

    def execute_matmul(self, a_addr, b_addr, m=None, n=None, k=None):
        """通过 PCIe 执行 GEMM"""
        # 加载 kernel 到 ITCM
        kernel_addr = self.pcie.load_kernel_to_itcm(...)
        # 设置参数
        self.pcie.write_bar0(0x10, a_addr)  # param A
        self.pcie.write_bar0(0x14, b_addr)  # param B
        # 启动
        self.pcie.write_bar0(0x04, kernel_addr)  # PC_START
        self.pcie.write_bar0(0x00, 0)  # release reset
        # 等待完成
        while not self.pcie.read_bar0(0x08) & 1:
            pass
        return 0x10000 + 0x3000  # 结果地址
