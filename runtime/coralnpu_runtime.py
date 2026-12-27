"""
CoralNPU 统一运行时 (Shared Runtime) — Command Processor 架构

三层框架 (PyTorch / vLLM / Triton) 共享的唯一 runtime 实现。

架构 (NVIDIA/AMD 风格: 前端 RISC-V + 后端 CP):
┌──────────────────────────────────────────────────────────────────────┐
│  Host (x86)                                                          │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐                     │
│  │ PyTorch    │  │ vLLM       │  │ Triton     │                     │
│  │ privateuse1│  │ platform   │  │ hw backend │                     │
│  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘                     │
│        └───────────────┼───────────────┘                             │
│                        ▼                                            │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ CoralNPURuntime                                              │   │
│  │  1. 构建命令包 (Command Packet)                              │   │
│  │  2. DMA 写入 SoC LPDDR                                       │   │
│  │  3. 写 doorbell → 前端 RISC-V                                │   │
│  │  4. 轮询 LPDDR → 等待 CP 完成                                │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                        │ PCIe DMA                                   │
└────────────────────────┼────────────────────────────────────────────┘
                         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  SoC (RISC-V Front-End + Command Processor Back-End)                │
│                                                                       │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ LPDDR                                                        │   │
│  │ ┌──────────────────┐  ┌──────────────────────────────────┐  │   │
│  │ │ 命令包队列        │  │ 数据缓冲区                        │  │   │
│  │ │ [pkt0][pkt1]...  │  │ [weights][acts]...               │  │   │
│  │ └────────┬─────────┘  └──────────────┬───────────────────┘  │   │
│  └─────────┼─────────────────────────────┼──────────────────────┘   │
│            │ 前端 RISC-V 取包             │                          │
│            ▼                             │                          │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ Front-End: RISC-V (取包 + 预处理)                           │   │
│  │  - 从 LPDDR 取命令包                                        │   │
│  │  - 解析命令类型, 校验合法性                                   │   │
│  │  - 填充 CP 内部队列                                          │   │
│  │  - 写回 status (PENDING → BUSY)                              │   │
│  └──────────────────────┬─────────────────────────────────────┘   │
│                         ▼                                           │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ Back-End: Command Processor (CP)                             │   │
│  │  - 从内部队列取命令                                          │   │
│  │  - dispatch 到执行引擎                                       │   │
│  │  - 完成 → 写回 status (DONE) → 通知 Host                     │   │
│  └───┬──────────────┬──────────────┬──────────────────────────┘   │
│      │              │              │                               │
│      ▼              ▼              ▼                               │
│  ┌────────┐  ┌──────────┐  ┌──────────┐                           │
│  │  NPU   │  │ 片上 DMA  │  │ 片上 MCU  │                           │
│  │ GEMM/  │  │ 数据搬运  │  │ 可信计算  │                           │
│  │ RVV/VME│  │ LPDDR↔DTCM│  │ 管理     │                           │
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

logger = logging.getLogger("CoralNPURuntime")


# ============================================================================
# 命令包格式 (Command Packet)
# ============================================================================

# 命令类型 (CP dispatch 到不同执行引擎)
CMD_GEMM       = 0x01   # → NPU (VME 矩阵引擎)
CMD_DMA        = 0x02   # → 片上 DMA (数据搬运)
CMD_MCU_TASK   = 0x03   # → 片上 MCU (可信计算管理)
CMD_RVV_OP     = 0x04   # → NPU (RVV 向量引擎)
CMD_FENCE      = 0x05   # → CP (同步屏障)
CMD_MEMCPY     = 0x06   # → 片上 DMA (内存拷贝)

# 命令包状态 (写回 LPDDR, Host 轮询)
ST_PENDING = 0x00   # 前端已入队, CP 未处理
ST_QUEUED  = 0x01   # CP 已取, 执行中
ST_DONE    = 0x02   # CP 已完成
ST_FAULT   = 0x03   # 出错


class CommandPacket:
    """
    命令包格式 (64 bytes, 写入 SoC LPDDR):

    ┌─────────────────────────────────────────────────────────────┐
    │  Header (16 bytes)                                         │
    │  ├── packet_id:  u32  (自增 ID, Host 用于 poll)           │
    │  ├── cmd_type:   u8   (GEMM/DMA/MCU_TASK/...)            │
    │  ├── status:     u8   (PENDING/QUEUED/DONE/FAULT)         │
    │  ├── priority:   u8   (0=normal, 1=high)                  │
    │  ├── reserve:    u16                                     │
    │  ├── seq:        u32  (序列号)                            │
    │  └── flags:      u32  (bit0=needs_reply, ...)             │
    │                                                             │
    │  Parameters (32 bytes, 命令相关)                           │
    │  ├── [0:3]  param0: 目的地址 / src_addr                   │
    │  ├── [4:7]  param1: 源地址   / dst_addr                   │
    │  ├── [8:11] param2: 长度     / M 维度                     │
    │  ├── [12:15]param3:          / N 维度                     │
    │  ├── [16:19]param4:          / K 维度                     │
    │  ├── [20:23]param5: kernel入口地址                        │
    │  ├── [24:27]param6: 数据指针0 (LPDDR)                     │
    │  └── [28:31]param7: 数据指针1 (LPDDR)                     │
    │                                                             │
    │  Trailer (16 bytes)                                        │
    │  ├── data_ptrs[0..3]: u32 × 4  (输入/输出数据地址)        │
    │  └── reserved: u32 × 0                                    │
    └─────────────────────────────────────────────────────────────┘
    """

    SIZE = 64
    HEADER_SIZE = 16
    PARAM_SIZE = 32
    TRAILER_SIZE = 16

    def __init__(self, packet_id: int = 0, cmd_type: int = CMD_GEMM):
        self.packet_id = packet_id
        self.cmd_type = cmd_type
        self.status = ST_PENDING
        self.priority = 0
        self.seq = 0
        self.flags = 0

        self.params: Dict[str, int] = {}
        self.data_ptrs: List[int] = []

    def pack(self) -> bytes:
        buf = bytearray(self.SIZE)
        struct.pack_into("<IBBHI", buf, 0,
                         self.packet_id, self.cmd_type, self.status,
                         self.priority, self.seq)
        struct.pack_into("<I", buf, 12, self.flags)

        param_keys = sorted(self.params.keys())
        for i, key in enumerate(param_keys):
            offset = self.HEADER_SIZE + i * 4
            if offset + 4 <= self.HEADER_SIZE + self.PARAM_SIZE:
                struct.pack_into("<I", buf, offset, self.params[key])

        for i, ptr in enumerate(self.data_ptrs):
            offset = self.HEADER_SIZE + self.PARAM_SIZE + i * 4
            if offset + 4 <= self.SIZE:
                struct.pack_into("<I", buf, offset, ptr)

        return bytes(buf)

    @classmethod
    def unpack(cls, data: bytes) -> "CommandPacket":
        pkt = cls()
        pkt.packet_id, pkt.cmd_type, pkt.status, pkt.priority, pkt.seq = \
            struct.unpack_from("<IBBHI", data, 0)
        pkt.flags = struct.unpack_from("<I", data, 12)[0]

        for i in range(8):
            offset = cls.HEADER_SIZE + i * 4
            if offset + 4 <= cls.HEADER_SIZE + cls.PARAM_SIZE:
                pkt.params[f"param{i}"] = struct.unpack_from("<I", data, offset)[0]

        for i in range(4):
            offset = cls.HEADER_SIZE + cls.PARAM_SIZE + i * 4
            if offset + 4 <= cls.SIZE:
                pkt.data_ptrs.append(struct.unpack_from("<I", data, offset)[0])

        return pkt

    def __repr__(self):
        return (f"Packet(id={self.packet_id}, type=0x{self.cmd_type:02X}, "
                f"status={self.status})")


# ============================================================================
# CoralNPU Runtime
# ============================================================================

class CoralNPURuntime:
    """
    CoralNPU 统一运行时 — Command Processor 架构。

    NVIDIA/AMD 风格: 前端 RISC-V 取包+预处理, 后端 CP dispatch。

    职责 (唯一实现, 三层共享):
    1. 命令包构建: 高层算子 → CommandPacket
    2. 命令包提交: DMA 写入 SoC LPDDR + doorbell
    3. 完成等待: 轮询 LPDDR 命令包 status
    4. 数据搬运: Host ↔ LPDDR (通过 PCIe DMA)

    模式:
    - "sim":  纯 Python 仿真
    - "qemu": QEMU SoC (LPDDR 通过 ivshmem)
    - "hw":   真实硬件 (PCIe DMA → LPDDR)
    """

    _instance = None
    _packet_id_counter = 0

    @classmethod
    def instance(cls, mode: str = "sim") -> "CoralNPURuntime":
        if cls._instance is None:
            cls._instance = cls(mode)
        return cls._instance

    def __init__(self, mode: str = "sim", bdf: str = "0000:01:00.0"):
        self.mode = mode
        self.bdf = bdf

        # SoC 内存布局 (LPDDR)
        self.lpddr_base = 0x00000000
        self.lpddr_size = 256 * 1024 * 1024  # 256 MB

        # 命令包队列区域 (LPDDR 低地址) — 前端 RISC-V 从这里取包
        self.cmd_queue_base = self.lpddr_base
        self.cmd_queue_size = 64 * 1024  # 64 KB (1024 个包)

        # 数据缓冲区 (LPDDR 高地址)
        self.data_base = self.cmd_queue_base + self.cmd_queue_size
        self.data_size = self.lpddr_size - self.cmd_queue_size

        self._cmd_queue_ptr = self.cmd_queue_base
        self._data_ptr = self.data_base

        # 仿真内存
        self._sim_memory = bytearray(self.lpddr_size)

        # PCIe 设备
        self._pcie = None
        if mode in ("qemu", "hw"):
            self._init_pcie()

        logger.info(f"CoralNPURuntime[{mode}]: LPDDR={self.lpddr_size}B, "
                     f"cmd_queue={self.cmd_queue_size}B, data={self.data_size}B")

    # ================================================================
    # 初始化
    # ================================================================

    def _init_pcie(self):
        from pcie_device import PCIeDevice
        pcie_mode = "qemu" if self.mode == "qemu" else "hw"
        self._pcie = PCIeDevice(self.bdf, mode=pcie_mode)
        logger.info(f"PCIe device initialized (mode={pcie_mode})")

    def init_device(self):
        """初始化 SoC: 前端 RISC-V + 后端 CP"""
        if self.mode in ("qemu", "hw"):
            self._pcie.write_bar0(0x18, 0x1)  # CP_INIT
        logger.info("SoC initialized (RISC-V front-end + CP back-end)")

    # ================================================================
    # 命令包提交 (核心接口)
    # ================================================================

    def _alloc_packet_id(self) -> int:
        CoralNPURuntime._packet_id_counter += 1
        return CoralNPURuntime._packet_id_counter

    def submit_packet(self, packet: CommandPacket) -> int:
        """
        提交命令包到 SoC LPDDR。

        流程 (NVIDIA/AMD 风格):
        1. DMA: 命令包 → LPDDR cmd_queue
        2. 写 doorbell → 前端 RISC-V 检测到新包
        3. RISC-V 取包 → 解析 → 填充 CP 内部队列
        4. CP dispatch → NPU/DMA/MCU
        5. CP 写回 status → Host 轮询

        Returns:
            packet_id
        """
        packet_id = packet.packet_id or self._alloc_packet_id()
        packet.packet_id = packet_id

        # 1. 分配 LPDDR 地址
        pkt_addr = self._cmd_queue_ptr
        self._cmd_queue_ptr += CommandPacket.SIZE
        if self._cmd_queue_ptr > self.cmd_queue_base + self.cmd_queue_size:
            raise MemoryError("Command queue full")

        # 2. DMA: Host → LPDDR
        self._write_lpddr(pkt_addr, packet.pack())

        # 3. 写 doorbell → 前端 RISC-V
        if self.mode in ("qemu", "hw"):
            self._pcie.write_bar0(0x10, packet_id)  # FE doorbell

        logger.info(f"Packet submitted: id={packet_id}, "
                     f"type=0x{packet.cmd_type:02X}, addr=0x{pkt_addr:X}")
        return packet_id

    def poll_packet(self, packet_id: int) -> int:
        """
        轮询命令包状态 (Host 读 LPDDR)。

        状态流转:
        PENDING → (RISC-V 取包) → QUEUED → (CP dispatch) → DONE/FAULT

        Returns:
            ST_DONE / ST_FAULT / ST_QUEUED / ST_PENDING
        """
        pkt_addr = self.cmd_queue_base + (packet_id - 1) * CommandPacket.SIZE

        if self.mode == "sim":
            data = self._sim_memory[pkt_addr:pkt_addr + CommandPacket.SIZE]
            return CommandPacket.unpack(data).status
        else:
            data = self._read_lpddr(pkt_addr, CommandPacket.SIZE)
            return CommandPacket.unpack(data).status

    def wait_packet(self, packet_id: int, timeout_ms: int = 10000) -> bool:
        """等待命令包完成 (轮询 LPDDR status)"""
        import time
        deadline = time.time() + timeout_ms / 1000.0
        while time.time() < deadline:
            status = self.poll_packet(packet_id)
            if status == ST_DONE:
                return True
            if status == ST_FAULT:
                raise RuntimeError(f"Packet {packet_id} faulted")
            time.sleep(0.0001)
        raise TimeoutError(f"Packet {packet_id} timeout")

    # ================================================================
    # 高层算子接口 (三层共享)
    # ================================================================

    def gemm(self, a, b):
        """GEMM: C = A × B → CP dispatch 到 NPU (VME)"""
        m, k = a.shape
        k2, n = b.shape
        assert k == k2

        a_addr = self._copy_to_lpddr(a)
        b_addr = self._copy_to_lpddr(b)
        c_addr = self._alloc_data(m * n * a.itemsize)

        pkt = CommandPacket(cmd_type=CMD_GEMM)
        pkt.params["param0"] = a_addr
        pkt.params["param1"] = b_addr
        pkt.params["param2"] = c_addr
        pkt.params["param3"] = m
        pkt.params["param4"] = n
        pkt.params["param5"] = k
        pkt.flags = 1

        pkt_id = self.submit_packet(pkt)
        self.wait_packet(pkt_id)
        return self._copy_from_lpddr(c_addr, (m, n), a.dtype)

    def dma_copy(self, src_addr: int, dst_addr: int, length: int) -> int:
        """片上 DMA 拷贝 → CP dispatch 到片上 DMA"""
        pkt = CommandPacket(cmd_type=CMD_DMA)
        pkt.params["param0"] = src_addr
        pkt.params["param1"] = dst_addr
        pkt.params["param2"] = length
        pkt_id = self.submit_packet(pkt)
        self.wait_packet(pkt_id)
        return pkt_id

    def mcu_task(self, entry_addr: int, param: int = 0) -> int:
        """MCU 可信计算任务 → CP dispatch 到片上 MCU"""
        pkt = CommandPacket(cmd_type=CMD_MCU_TASK)
        pkt.params["param0"] = entry_addr
        pkt.params["param1"] = param
        pkt_id = self.submit_packet(pkt)
        self.wait_packet(pkt_id)
        return pkt_id

    def rvv_op(self, kernel_addr: int, input_ptrs: List[int],
                output_ptrs: List[int]) -> int:
        """RVV 向量运算 → CP dispatch 到 NPU (RVV)"""
        pkt = CommandPacket(cmd_type=CMD_RVV_OP)
        pkt.params["param0"] = kernel_addr
        pkt.data_ptrs = input_ptrs + output_ptrs
        pkt_id = self.submit_packet(pkt)
        self.wait_packet(pkt_id)
        return pkt_id

    def fence(self) -> int:
        """同步屏障 → CP"""
        pkt = CommandPacket(cmd_type=CMD_FENCE)
        pkt_id = self.submit_packet(pkt)
        self.wait_packet(pkt_id)
        return pkt_id

    # ================================================================
    # 数据搬运 (Host ↔ LPDDR)
    # ================================================================

    def _copy_to_lpddr(self, data) -> int:
        addr = self._alloc_data(
            data.nbytes if hasattr(data, 'nbytes') else len(data)
        )
        self._write_lpddr(addr, data)
        return addr

    def _copy_from_lpddr(self, addr: int, shape, dtype):
        if np is not None:
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            result = np.empty(shape, dtype=dtype)
            self._read_lpddr(addr, result)
            return result
        return None

    def _alloc_data(self, size: int) -> int:
        addr = self._data_ptr
        self._data_ptr += size
        if self._data_ptr > self.data_base + self.data_size:
            raise MemoryError(f"LPDDR data full: need {size}B")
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
        return "coralnpu"

    def get_total_memory(self) -> int:
        return self.lpddr_size

    def get_free_memory(self) -> int:
        data_used = self._data_ptr - self.data_base
        return self.lpddr_size - data_used

    def dump_status(self):
        print(f"  Device: {self.get_device_name()} (mode={self.mode})")
        print(f"  LPDDR: {self.lpddr_size / 1024 / 1024:.0f} MB")
        print(f"  Cmd Queue: {self._cmd_queue_ptr - self.cmd_queue_base}/"
             f"{self.cmd_queue_size} B used")
        print(f"  Data: {self._data_ptr - self.data_base}/"
             f"{self.data_size} B used")

    def _host_phys(self, data) -> int:
        if hasattr(data, 'ctypes'):
            return data.ctypes.data
        return id(data)
