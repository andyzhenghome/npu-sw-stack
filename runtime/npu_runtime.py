"""
NPU 统一运行时 (Shared Runtime) — NVIDIA 架构对齐

三层框架 (PyTorch / vLLM / Triton) 共享的唯一 runtime 实现。

NVIDIA GPU 架构 (Ampere/Hopper):
┌──────────────────────────────────────────────────────────────────────┐
│  Host (x86)                                                          │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐                     │
│  │ PyTorch    │  │ vLLM       │  │ Triton     │                     │
│  │ privateuse1│  │ platform   │  │ hw backend │                     │
│  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘                     │
│        └───────────────┼───────────────┘                             │
│                        ▼                                            │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ NPURuntime (NVIDIA-style)                                │   │
│  │  1. 构建 push buffer (线性命令流)                             │   │
│  │  2. DMA → LPDDR push buffer 区域                             │   │
│  │  3. 写 doorbell → 推进 put pointer                           │   │
│  │  4. 轮询 semaphore → 等引擎完成                              │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                        │ PCIe DMA                                    │
└────────────────────────┼────────────────────────────────────────────┘
                         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  SoC (NVIDIA GPU 风格)                                              │
│                                                                       │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ LPDDR                                                        │   │
│  │ ┌────────────────────────┐  ┌────────────────────────────┐  │   │
│  │ │ Push Buffer (命令流)    │  │ 数据缓冲区                  │  │   │
│  │ │ [cmd][cmd][cmd]...     │  │ [weights][acts][sem]...   │  │   │
│  │ │ put_ptr →               │  │                            │  │   │
│  │ └───────────┬────────────┘  └──────────────┬─────────────┘  │   │
│  └─────────────┼────────────────────────────────┼───────────────┘   │
│                │                                  │                   │
│  ┌─────────────▼────────────────────────────────────────────────┐  │
│  │ 前端: RISC-V (取命令 + 预处理)                    │  │
│  │  - doorbell 中断 → 检测 put_ptr 前进                        │  │
│  │  - 从 push buffer 取命令 (get_ptr 前进)                      │  │
│  │  - 解析命令 → 填入命令处理器队列                             │  │
│  │  - 写 semaphore (引擎完成时)                                  │  │
│  └──────────────────────┬─────────────────────────────────────┘  │
│                         ▼                                           │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ Command Processor (CP) — 后端 dispatch                        │  │
│  │  - 从队列取命令 → dispatch 到引擎                            │  │
│  │  - 引擎完成 → 写 semaphore → 通知 Host                       │  │
│  └───┬──────────────┬──────────────┬──────────────────────────┘  │
│      │              │              │                               │
│      ▼              ▼              ▼                               │
│  ┌────────┐  ┌──────────┐  ┌──────────┐                           │
│  │Compute │  │  Copy     │  │Management│                           │
│  │Engine  │  │  Engine   │  │Engine    │                           │
│  │(NPU    │  │ (DMA)    │  │(MCU)     │                           │
│  │VME/RVV)│  │          │  │          │                           │
│  └────────┘  └──────────┘  └──────────┘                           │
└──────────────────────────────────────────────────────────────────────┘
"""

import logging
import struct
from typing import Optional, Dict, Any, List

try:
    import numpy as np
except ImportError:
    np = None

logger = logging.getLogger("NPURuntime")


# ============================================================================
# NVIDIA 命令格式 (Push Buffer 中的命令)
# ============================================================================

# 引擎类型 (NVIDIA: Graphics / Compute / Copy / Video)
ENGINE_COMPUTE = 0x01   # NPU (VME + RVV)
ENGINE_COPY    = 0x02   # 片上 DMA
ENGINE_MGMT    = 0x03   # MCU (管理)
ENGENCE_VIDEO  = 0x04   # 视频引擎

# 操作码 (NVIDIA 风格: 每条命令 10 bytes = op + engine + 4×u16)
OP_GEMM       = 0x01   # Compute: C = A × B
OP_RVV_OP     = 0x02   # Compute: 向量运算
OP_MEMCPY     = 0x03   # Copy: 内存拷贝
OP_MCU_TASK   = 0x04   # Mgmt: 可信计算任务
OP_FENCE      = 0x05   # 同步屏障
OP_SEM_SIGNAL  = 0x06   # Semaphore: 信号量
OP_SEM_WAIT    = 0x07   # Semaphore: 等待信号量

# 参数块中的 dtype 编码 (对应 numpy dtype.str, 小端)
_DTYPE_CODES = {
    "<f4": 0, "<f2": 1, "<f8": 2,
    "<i4": 3, "<i1": 4, "<u4": 5, "<u1": 6,
}
_DTYPE_BY_CODE = {v: k for k, v in _DTYPE_CODES.items()}


class NPUCommand:
    """
    NVIDIA 风格命令 (10 bytes, Push Buffer 中的线性命令流)。

    ┌──────────────────────────────────────────────────────────┐
    │  10-byte 命令格式 (NVIDIA 风格紧凑格式)                   │
    │  ┌────────────────────────────────────────────────────┐  │
    │  │  op:       u8  (操作码)                           │  │
    │  │  engine:   u8  (Compute/Copy/Mgmt)                │  │
    │  │  param0:   u16 (参数0: 地址低16位或维度)            │  │
    │  │  param1:   u16 (参数1: 地址高16位或维度)            │  │
    │  │  param2:   u16 (参数2: 地址低16位或长度)            │  │
    │  │  param3:   u16 (参数3: 地址高16位或长度)            │  │
    │  └────────────────────────────────────────────────────┘  │
    │                                                          │
    │  地址编码: 32-bit 地址 = param1:param0 (高:低)          │
    │  命令参数: param0:param1 = 参数块地址 (LPDDR data 区)    │
    │            param2:param3 = semaphore 地址                │
    │  参数块: u32 数组, 格式由各引擎定义 (见 _exec_command)    │
    └──────────────────────────────────────────────────────────┘
    """

    SIZE = 10  # op(1) + engine(1) + param0..3(2×4)

    def __init__(self, op: int = OP_GEMM, engine: int = ENGINE_COMPUTE):
        self.op = op
        self.engine = engine
        self.param0 = 0  # u16
        self.param1 = 0  # u16
        self.param2 = 0  # u16
        self.param3 = 0  # u16

    def pack(self) -> bytes:
        """打包为 10-byte 命令"""
        return struct.pack("<BBHHHH",
                           self.op, self.engine,
                           self.param0, self.param1,
                           self.param2, self.param3)

    @classmethod
    def unpack(cls, data: bytes) -> "NPUCommand":
        cmd = cls()
        cmd.op, cmd.engine, cmd.param0, cmd.param1, cmd.param2, cmd.param3 = \
            struct.unpack("<BBHHHH", data[:cls.SIZE])
        return cmd

    def set_addr(self, index: int, addr: int):
        """设置地址 (32-bit → param1:param0)"""
        if index == 0:
            self.param0 = addr & 0xFFFF
            self.param1 = (addr >> 16) & 0xFFFF
        elif index == 1:
            self.param2 = addr & 0xFFFF
            self.param3 = (addr >> 16) & 0xFFFF

    def get_addr(self, index: int) -> int:
        """获取地址"""
        if index == 0:
            return self.param1 << 16 | self.param0
        elif index == 1:
            return self.param3 << 16 | self.param2

    def __repr__(self):
        return f"Cmd(op=0x{self.op:02X}, engine={self.engine}, " \
               f"p0={self.param0}, p1={self.param1}, p2={self.param2}, p3={self.param3})"


# ============================================================================
# Semaphore (NVIDIA 风格: GPU 写 semaphore → Host 轮询)
# ============================================================================

class Semaphore:
    """
    NVIDIA 信号量 (semaphore)。

    引擎完成时写 semaphore 值 → Host 轮询 semaphore 内存地址。
    """
    def __init__(self, addr: int, value: int = 0):
        self.addr = addr   # LPDDR 中的 semaphore 地址
        self.value = value # 当前值

    def signal(self, increment: int = 1):
        """引擎写 semaphore (GPU → LPDDR)"""
        self.value += increment

    def wait(self, expected: int, timeout_ms: int = 10000) -> bool:
        """Host 轮询 semaphore (Host → LPDDR)"""
        import time
        deadline = time.time() + timeout_ms / 1000.0
        while time.time() < deadline:
            if self.value >= expected:
                return True
            time.sleep(0.0001)
        return False


# ============================================================================
# NPU Runtime — NVIDIA 架构对齐
# ============================================================================

class NPURuntime:
    """
    NPU 统一运行时 — NVIDIA GPU 架构对齐。

    NVIDIA 关键机制:
    1. Push Buffer: 线性命令流 (不是离散命令包)
    2. Put/Get Pointer: Host 写 put_ptr, GPU 读 get_ptr
    3. Doorbell: MMIO 写 → 通知 RISC-V 前端有新命令
    4. RISC-V 前端: 取命令 → 填 CP 队列
    5. Semaphore: 引擎完成 → 写 semaphore → Host 轮询
    6. Engine: Compute(NPU) / Copy(DMA) / Mgmt(MCU)

    模式:
    - "sim":  纯 Python 仿真
    - "qemu": QEMU SoC (LPDDR 通过 ivshmem)
    - "hw":   真实硬件 (PCIe DMA → LPDDR)
    """

    _instance = None

    @classmethod
    def instance(cls, mode: str = "sim") -> "NPURuntime":
        if cls._instance is None:
            cls._instance = cls(mode)
        return cls._instance

    def __init__(self, mode: str = "sim", bdf: str = "0000:01:00.0"):
        self.mode = mode
        self.bdf = bdf

        # LPDDR 布局 (NVIDIA: push buffer 在 VRAM 低地址)
        self.lpddr_base = 0x00000000
        self.lpddr_size = 256 * 1024 * 1024  # 256 MB

        # Push Buffer 区域 (LPDDR 低地址, 命令流)
        self.push_buffer_base = self.lpddr_base
        self.push_buffer_size = 64 * 1024  # 64 KB

        # Put pointer (Host 写: 命令写到哪了)
        self.put_ptr = self.push_buffer_base
        # Get pointer (RISC-V 读: 取到哪了, 前端维护)

        # Semaphore 区域 (LPDDR 命令流之后)
        self.semaphore_base = self.push_buffer_base + self.push_buffer_size
        self.semaphore_size = 4 * 1024  # 4 KB (1024 个 semaphore)

        # 数据缓冲区 (LPDDR 高地址)
        self.data_base = self.semaphore_base + self.semaphore_size
        self.data_size = self.lpddr_size - (self.data_base - self.lpddr_base)

        self._data_ptr = self.data_base

        # RISC-V 前端取指针 (sim 模式: runtime 内部的仿真前端维护)
        self.get_ptr = self.push_buffer_base

        # semaphore 分配游标 + 地址 -> 句柄映射 (引擎完成时更新 value)
        self._sem_slot = 0
        self._semaphores: Dict[int, Semaphore] = {}

        # 仿真内存
        self._sim_memory = bytearray(self.lpddr_size)

        # PCIe 设备
        self._pcie = None
        if mode in ("qemu", "hw"):
            self._init_pcie()

        logger.info(f"NPURuntime[{mode}]: LPDDR={self.lpddr_size}B, "
                     f"push_buffer={self.push_buffer_size}B, "
                     f"semaphore={self.semaphore_size}B, data={self.data_size}B")

    # ================================================================
    # 初始化
    # ================================================================

    def _init_pcie(self):
        from pcie_device import PCIeDevice
        pcie_mode = "qemu" if self.mode == "qemu" else "hw"
        self._pcie = PCIeDevice(self.bdf, mode=pcie_mode)
        logger.info(f"PCIe device initialized (mode={pcie_mode})")

    def init_device(self):
        """初始化 SoC (RISC-V 前端 + CP + 引擎)"""
        if self.mode in ("qemu", "hw"):
            self._pcie.write_bar0(0x18, 0x1)  # RISC_V_INIT
        logger.info("SoC initialized (RISC-V front-end + CP + Engines)")

    # ================================================================
    # Push Buffer 提交 (NVIDIA 核心机制)
    # ================================================================

    def push_command(self, cmd: NPUCommand):
        """
        提交命令到 push buffer (NVIDIA 风格)。

        流程:
        1. 写入命令到 push buffer (put_ptr 前进)
        2. 写 doorbell → 通知 RISC-V 前端有新命令

        Host 只管写 push buffer + 推 doorbell, 不等完成。
        """
        if self.put_ptr + NPUCommand.SIZE > \
                self.push_buffer_base + self.push_buffer_size:
            raise MemoryError("Push buffer full")

        # 1. 写入命令 (put_ptr 前进)
        self._write_lpddr(self.put_ptr, cmd.pack())
        self.put_ptr += NPUCommand.SIZE

        # 2. 写 doorbell → 通知 RISC-V 前端 (NVIDIA: MMIO write advances put pointer)
        if self.mode in ("qemu", "hw"):
            self._pcie.write_bar0(0x10, self.put_ptr)  # DOORBELL: put_ptr
        else:
            # sim: 仿真的 RISC-V 前端 + CP 立即取命令并执行
            self._sim_consume()

        logger.debug(f"Pushed command: {cmd}, put_ptr=0x{self.put_ptr:X}")

    def push_commands(self, cmds: List[NPUCommand]):
        """批量提交命令 (NVIDIA: 连续写入 push buffer, 最后一次 doorbell)"""
        for cmd in cmds:
            self.push_command(cmd)
        # doorbell 已在最后一条 push_command 中触发

    # ================================================================
    # Semaphore (NVIDIA 完成通知机制)
    # ================================================================

    def alloc_semaphore(self) -> Semaphore:
        """分配 semaphore (NVIDIA: 每个任务一个 semaphore)"""
        max_slots = max(1, self.semaphore_size // 4)
        addr = self.semaphore_base + (self._sem_slot % max_slots) * 4
        self._sem_slot += 1

        # LPDDR 中的初值 = 0
        self._write_lpddr(addr, struct.pack("<I", 0))

        sem = Semaphore(addr, 0)
        self._semaphores[addr] = sem
        return sem

    def wait_semaphore(self, sem: Semaphore, timeout_ms: int = 10000) -> bool:
        """
        等待 semaphore (NVIDIA: Host 轮询 semaphore 内存)。

        引擎完成时写 semaphore → Host 轮询到值变化 → 继续。
        """
        if self.mode == "sim":
            return sem.wait(1, timeout_ms)
        else:
            # qemu/hw: DMA 读 semaphore 内存
            import time
            deadline = time.time() + timeout_ms / 1000.0
            while time.time() < deadline:
                data = self._read_lpddr(sem.addr, 4)
                value = struct.unpack("<I", data)[0]
                if value >= 1:
                    return True
                time.sleep(0.0001)
            return False

    def signal_semaphore(self, sem: Semaphore):
        """Host 写 semaphore (用于同步)"""
        if self.mode == "sim":
            sem.signal(1)
        else:
            self._write_lpddr(sem.addr, struct.pack("<I", 1))

    # ================================================================
    # 高层算子接口 (NVIDIA: 命令写入 push buffer + semaphore 等待)
    # ================================================================

    def gemm(self, a, b):
        """
        GEMM: C = A × B (NVIDIA: Compute Engine)

        流程:
        1. DMA: A, B → LPDDR data
        2. 参数块 [A, B, C 地址, M, N, K, dtype] 写入 LPDDR data
        3. 写 OP_GEMM 命令到 push buffer (参数块地址 + semaphore 地址)
        4. doorbell → RISC-V 取命令 → CP dispatch → Compute Engine
        5. 引擎完成 → 写 semaphore → Host 轮询到
        6. DMA: C → Host
        """
        a = np.asarray(a)
        b = np.asarray(b)
        m, k = a.shape
        k2, n = b.shape
        assert k == k2, f"GEMM 维度不匹配: A{K}={k} vs B{K}={k2}"

        # 1. DMA: A, B → LPDDR
        a_addr = self._copy_to_lpddr(a)
        b_addr = self._copy_to_lpddr(b)
        c_addr = self._alloc_data(m * n * a.itemsize)

        # 2. 参数块 (引擎从 LPDDR 读, 10-byte 命令只带地址)
        pb_addr = self._write_param_block([
            a_addr, b_addr, c_addr, m, n, k,
            _DTYPE_CODES.get(a.dtype.str, 0),
        ])

        # 3. 命令: param0:param1 = 参数块, param2:param3 = semaphore
        sem = self.alloc_semaphore()
        cmd = NPUCommand(op=OP_GEMM, engine=ENGINE_COMPUTE)
        cmd.set_addr(0, pb_addr)
        cmd.set_addr(1, sem.addr)
        self.push_command(cmd)

        # 4. 等待 semaphore (NVIDIA: Host 轮询 semaphore 内存)
        if not self.wait_semaphore(sem):
            raise RuntimeError("GEMM 超时: semaphore 未被引擎触发")

        # 5. DMA: C → Host
        return self._copy_from_lpddr(c_addr, (m, n), a.dtype)

    def memcpy(self, src_addr: int, dst_addr: int, length: int) -> int:
        """
        内存拷贝 (NVIDIA: Copy Engine)

        OP_MEMCPY 命令 → RISC-V → CP → Copy Engine (DMA)
        """
        pb_addr = self._write_param_block([src_addr, dst_addr, length])

        cmd = NPUCommand(op=OP_MEMCPY, engine=ENGINE_COPY)
        cmd.set_addr(0, pb_addr)

        sem = self.alloc_semaphore()
        cmd.set_addr(1, sem.addr)
        self.push_command(cmd)
        if not self.wait_semaphore(sem):
            raise RuntimeError("MEMCPY 超时: semaphore 未被引擎触发")
        return sem.addr

    def mcu_task(self, entry_addr: int, param: int = 0) -> int:
        """
        MCU 可信计算任务 (NVIDIA: Management Engine)

        OP_MCU_TASK 命令 → RISC-V → CP → Management Engine (MCU)
        """
        pb_addr = self._write_param_block([entry_addr, param])

        cmd = NPUCommand(op=OP_MCU_TASK, engine=ENGINE_MGMT)
        cmd.set_addr(0, pb_addr)

        sem = self.alloc_semaphore()
        cmd.set_addr(1, sem.addr)
        self.push_command(cmd)
        if not self.wait_semaphore(sem):
            raise RuntimeError("MCU 任务超时: semaphore 未被引擎触发")
        return sem.addr

    def rvv_op(self, kernel_addr: int, input_ptrs: List[int],
                output_ptrs: List[int]) -> int:
        """RVV 向量运算 (NVIDIA: Compute Engine)"""
        pb_addr = self._write_param_block([
            kernel_addr,
            len(input_ptrs), input_ptrs[0] if input_ptrs else 0,
            len(output_ptrs), output_ptrs[0] if output_ptrs else 0,
        ])

        cmd = NPUCommand(op=OP_RVV_OP, engine=ENGINE_COMPUTE)
        cmd.set_addr(0, pb_addr)

        sem = self.alloc_semaphore()
        cmd.set_addr(1, sem.addr)
        self.push_command(cmd)
        if not self.wait_semaphore(sem):
            raise RuntimeError("RVV 运算超时: semaphore 未被引擎触发")
        return sem.addr

    def fence(self):
        """同步屏障 (NVIDIA: fence command)"""
        cmd = NPUCommand(op=OP_FENCE, engine=ENGINE_COMPUTE)
        self.push_command(cmd)
        if self.mode == "sim":
            self._sim_consume()

    def submit_work(self, cmds: List[NPUCommand],
                     sem: Semaphore = None) -> int:
        """
        批量提交工作 (NVIDIA: 一次 doorbell 推一批命令)。

        1. 连续写入 push buffer
        2. 一次 doorbell
        3. 等 semaphore
        """
        self.push_commands(cmds)
        if sem:
            self.wait_semaphore(sem)
        return len(cmds)

    # ================================================================
    # 参数块 & sim 仿真前端 (RISC-V 取命令 → CP dispatch → 引擎执行)
    # ================================================================

    def _write_param_block(self, values) -> int:
        """参数块写入 LPDDR data 区, 返回地址"""
        data = struct.pack("<%dI" % len(values), *values)
        addr = self._alloc_data(len(data))
        self._write_lpddr(addr, data)
        return addr

    def _read_param_block(self, addr: int, count: int):
        """从 LPDDR 读参数块"""
        raw = self._read_lpddr(addr, count * 4)
        return struct.unpack("<%dI" % count, raw)

    def _sim_consume(self):
        """仿真前端: 取 push buffer 中 [get_ptr, put_ptr) 的命令并执行"""
        while self.get_ptr + NPUCommand.SIZE <= self.put_ptr:
            raw = self._read_lpddr(self.get_ptr, NPUCommand.SIZE)
            cmd = NPUCommand.unpack(raw)
            self.get_ptr += NPUCommand.SIZE
            self._exec_command(cmd)

    def _exec_command(self, cmd: "NPUCommand"):
        """仿真引擎: 执行一条命令 (仅 sim 模式), 完成后写 semaphore"""
        pb_addr = cmd.get_addr(0)
        sem_addr = cmd.get_addr(1)

        if cmd.op in (OP_GEMM, OP_MEMCPY, OP_MCU_TASK, OP_RVV_OP) and \
                not (self.data_base <= pb_addr < self.lpddr_size):
            raise RuntimeError(f"非法参数块地址: 0x{pb_addr:X}")

        if cmd.op == OP_GEMM:
            a, b, c, m, n, k, dt = self._read_param_block(pb_addr, 7)
            dtype = np.dtype(_DTYPE_BY_CODE.get(dt, "<f4"))
            if a + m * k * dtype.itemsize > self.lpddr_size or \
                    b + k * n * dtype.itemsize > self.lpddr_size or \
                    c + m * n * dtype.itemsize > self.lpddr_size:
                raise RuntimeError(
                    f"GEMM 缓冲区越界: A@0x{a:X} B@0x{b:X} C@0x{c:X} "
                    f"[{m},{k}]x[{k},{n}] dtype={dtype}")
            ma = np.ndarray((m, k), dtype=dtype, buffer=self._sim_memory, offset=a)
            mb = np.ndarray((k, n), dtype=dtype, buffer=self._sim_memory, offset=b)
            mc = np.ndarray((m, n), dtype=dtype, buffer=self._sim_memory, offset=c)
            np.matmul(ma, mb, out=mc)
        elif cmd.op == OP_MEMCPY:
            src, dst, length = self._read_param_block(pb_addr, 3)
            self._sim_memory[dst:dst + length] = \
                self._sim_memory[src:src + length]
        else:
            # OP_MCU_TASK / OP_RVV_OP / OP_FENCE: sim 模式无副作用
            pass

        if sem_addr:
            self._signal_sem(sem_addr)

    def _signal_sem(self, addr: int):
        """引擎完成: semaphore 值 +1 (LPDDR 与 Host 句柄同步)"""
        value = struct.unpack("<I", self._read_lpddr(addr, 4))[0] + 1
        self._write_lpddr(addr, struct.pack("<I", value))
        sem = self._semaphores.get(addr)
        if sem is not None:
            sem.value = value

    # ================================================================
    # 数据搬运 (Host ↔ LPDDR) — 三层框架共用的公开接口
    # ================================================================

    def alloc_lpddr(self, size: int) -> int:
        """在 LPDDR data 区分配空间, 返回地址"""
        return self._alloc_data(size)

    def copy_tensor_to_npu(self, data) -> int:
        """Host → LPDDR: 返回数据在 LPDDR 中的地址"""
        return self._copy_to_lpddr(data)

    def copy_tensor_from_npu(self, addr: int, shape, dtype):
        """LPDDR → Host: 读回 addr 处 shape/dtype 指定的数组"""
        return self._copy_from_lpddr(addr, shape, dtype)

    def load_kernel(self, elf: bytes) -> int:
        """加载 kernel 二进制到 LPDDR 指令区, 返回入口地址"""
        blob = bytes(elf)
        addr = self._alloc_data(len(blob))
        self._write_lpddr(addr, blob)
        logger.debug(f"Kernel loaded @ 0x{addr:X} ({len(blob)}B)")
        return addr

    def _copy_to_lpddr(self, data) -> int:
        addr = self._alloc_data(
            data.nbytes if hasattr(data, 'nbytes') else len(data)
        )
        self._write_lpddr(addr, data)
        return addr

    def _copy_from_lpddr(self, addr: int, shape, dtype):
        if np is None:
            return None
        dtype = np.dtype(dtype)
        size = int(np.prod(shape)) * dtype.itemsize
        raw = self._read_lpddr(addr, size)
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()

    def _alloc_data(self, size: int) -> int:
        addr = self._data_ptr
        self._data_ptr += size
        if self._data_ptr > self.lpddr_base + self.lpddr_size:
            raise MemoryError(f"LPDDR full: need {size}B")
        return addr

    def _write_lpddr(self, addr: int, data):
        if self.mode == "sim":
            if np is not None and isinstance(data, np.ndarray):
                self._sim_memory[addr:addr + data.nbytes] = data.tobytes()
            else:
                self._sim_memory[addr:addr + len(data)] = data
        else:
            nbytes = data.nbytes if hasattr(data, 'nbytes') else len(data)
            self._pcie.write_dma_descriptor(
                index=0, src_addr=self._host_phys(data),
                dst_addr=addr, length=nbytes, direction="H2D")
            self._pcie.ring_doorbell()
            self._pcie.wait_dma()

    def _read_lpddr(self, addr: int, size: int) -> bytes:
        if self.mode == "sim":
            return bytes(self._sim_memory[addr:addr + size])
        else:
            result = bytearray(size)
            self._pcie.write_dma_descriptor(
                index=1, src_addr=addr,
                dst_addr=self._host_phys(result),
                length=size, direction="D2H")
            self._pcie.ring_doorbell()
            self._pcie.wait_dma()
            return bytes(result)

    # ================================================================
    # 设备查询
    # ================================================================

    def get_device_name(self) -> str:
        return "npu"

    def get_total_memory(self) -> int:
        return self.lpddr_size

    def get_free_memory(self) -> int:
        data_used = self._data_ptr - self.data_base
        return self.lpddr_size - data_used

    def dump_status(self):
        print(f"  Device: {self.get_device_name()} (mode={self.mode})")
        print(f"  LPDDR: {self.lpddr_size / 1024 / 1024:.0f} MB")
        print(f"  Push Buffer: {self.push_buffer_size}B, "
             f"get_ptr=0x{self.get_ptr:X}, put_ptr=0x{self.put_ptr:X}")
        print(f"  Semaphore: {self.semaphore_size}B "
             f"({self._sem_slot} 个已分配)")
        print(f"  Data: {self._data_ptr - self.data_base}/"
             f"{self.data_size} B used")

    def _host_phys(self, data) -> int:
        if hasattr(data, 'ctypes'):
            return data.ctypes.data
        return id(data)
