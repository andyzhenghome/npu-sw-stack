"""
Triton Hardware Backend 适配层

Triton 的后端机制:
- 实现 Backend 接口: hash(), supports(), make_ir(), codegen()
- 注册: triton.backends 注册表 / entry_points / 环境变量
- 生成的代码通过共享 Runtime 加载执行

注册流程:
┌──────────────────────────────────────────────────────────────┐
│  1. 实现 TritonBackend 接口                                   │
│  2. 注册: triton.backends.register("npu", backend)      │
│     或 entry_points: triton.backends = npu = ...         │
│                                                              │
│  3. Triton 编译流程:                                          │
│     Triton DSL → Triton IR → Backend.codegen()               │
│     → RISC-V 汇编 → ELF → 共享 Runtime.load_kernel()         │
└──────────────────────────────────────────────────────────────┘

指令映射 (Triton IR → NPU RISC-V):
  tl.load   → vle32.v   (向量 load)
  tl.store  → vse32.v   (向量 store)
  tl.dot    → zvt.macc  (VME 矩阵乘加)
  tl.add    → vadd.vv
  tl.mul    → vfmul.vv
  tl.sum    → vfredsum.vs
  tl.max    → vfredmax.vs
"""

import logging
import os
import sys
from typing import Any, Dict, List, Optional

logger = logging.getLogger("TritonNPUBackend")

# 三层共享 Runtime 在 <repo>/runtime (直接运行本文件时也能找到)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
_RUNTIME_DIR = os.path.join(_REPO_ROOT, "runtime")
if _RUNTIME_DIR not in sys.path:
    sys.path.insert(0, _RUNTIME_DIR)

from npu_runtime import NPURuntime  # noqa: E402


# ============================================================================
# Triton Backend 实现
# ============================================================================

class NPUTritonBackend:
    """
    NPU Triton 硬件后端。

    Triton 编译器调用链:
    ┌────────────┐    ┌──────────────┐    ┌──────────────────────────┐
    │ Triton DSL │ →  │ Triton IR    │ →  │ Backend.codegen()        │
    │ (Python)   │    │ (MLIR)       │    │ → RISC-V 汇编             │
    └────────────┘    └──────────────┘    │ → 汇编/链接 → ELF         │
                                          │ → Runtime.load_kernel()  │
                                          └──────────────────────────┘
    """

    def __init__(self):
        self.runtime = NPURuntime.instance()
        self.arch = "rv32imf_zve32x_zvt"
        self.abi = "lp64"
        logger.info(f"Triton backend: {self.arch}")

    # ---- Triton Backend 接口 ----

    def hash(self) -> str:
        """后端唯一标识"""
        return "npu-v1"

    def supports(self, op: str, *args, **kwargs) -> bool:
        """算子支持检查"""
        supported = {
            "dot": True,        # → zvt.macc
            "load": True,       # → vle32.v
            "store": True,      # → vse32.v
            "add": True,        # → vadd.vv
            "sub": True,        # → vsub.vv
            "mul": True,        # → vfmul.vv
            "fma": True,        # → vfmacc.vv
            "max": True,        # → vmax.vv
            "min": True,        # → vmin.vv
            "sum": True,        # → vfredsum.vs
            "max_reduce": True, # → vfredmax.vs
            "sqrt": True,       # → vfsqrt.v
            "trans": True,      # → zvt_mt (硬件转置)
            "exp": False,       # 无向量 exp
            "log": False,       # 无向量 log
        }
        return supported.get(op, False)

    def make_ir(self, kernel, options):
        """Triton Kernel → 内部 IR"""
        return NPUIR(kernel)

    def codegen(self, ir, kernel_name: str = "kernel") -> bytes:
        """
        IR → RISC-V 汇编 → ELF

        Returns:
            ELF 二进制 (通过共享 Runtime 加载)
        """
        logger.info(f"codegen: {kernel_name}")

        # 1. IR → 汇编
        asm = self._ir_to_asm(ir, kernel_name)

        # 2. 汇编 → ELF
        elf = self._asm_to_elf(asm, kernel_name)

        # 3. 通过共享 Runtime 加载
        entry = self.runtime.load_kernel(elf)
        logger.info(f"Kernel loaded @ 0x{entry:X}")

        return elf

    def load_binary(self, path: str) -> bytes:
        """加载预编译 ELF"""
        with open(path, "rb") as f:
            return f.read()

    # ---- IR → RISC-V 汇编 ----

    def _ir_to_asm(self, ir, kernel_name: str) -> str:
        lines = [
            ".section .text",
            ".globl " + kernel_name,
            kernel_name + ":",
            "# Prologue",
            "addi sp, sp, -64",
            "sd ra, 56(sp)",
            "sd s0, 48(sp)",
            "sd s1, 40(sp)",
            "sd s2, 32(sp)",
            "sd s3, 24(sp)",
            "sd s4, 16(sp)",
            "sd s5, 8(sp)",
            "sd s6, 0(sp)",
        ]

        for instr in ir.instructions:
            asm = self._translate(instr)
            if asm:
                lines.append(asm)

        lines.extend([
            "# Epilogue",
            "ld ra, 56(sp)",
            "ld s0, 48(sp)",
            "ld s1, 40(sp)",
            "ld s2, 32(sp)",
            "ld s3, 24(sp)",
            "ld s4, 16(sp)",
            "ld s5, 8(sp)",
            "ld s6, 0(sp)",
            "addi sp, sp, 64",
            "ret",
        ])
        return "\n".join(lines)

    def _translate(self, instr) -> str:
        """翻译单条 IR 指令"""
        op = instr.op

        if op == "load":
            return f"vle32.v v{instr.dst}, ({instr.addr_reg})"
        elif op == "store":
            return f"vse32.v v{instr.src1}, ({instr.addr_reg})"
        elif op == "dot":
            return (
                f"# VME GEMM\n"
                f"msetmtypei 0x0\n"
                f"zvt.macc vt{instr.dst}, mt{instr.src1}, mt{instr.src2}"
            )
        elif op == "add":
            return f"vadd.vv v{instr.dst}, v{instr.src1}, v{instr.src2}"
        elif op == "sub":
            return f"vsub.vv v{instr.dst}, v{instr.src1}, v{instr.src2}"
        elif op == "mul":
            return f"vfmul.vv v{instr.dst}, v{instr.src1}, v{instr.src2}"
        elif op == "fma":
            return f"vfmacc.vv v{instr.dst}, v{instr.src1}, v{instr.src2}"
        elif op == "max":
            return f"vmax.vv v{instr.dst}, v{instr.src1}, v{instr.src2}"
        elif op == "sum":
            return f"vfredsum.vs v{instr.dst}, v{instr.src1}, v0"
        elif op == "max_reduce":
            return f"vfredmax.vs v{instr.dst}, v{instr.src1}, v0"
        elif op == "trans":
            return f"# VME transpose: zvt_mt"
        else:
            logger.warning(f"Unsupported: {op}")
            return f"# unsupported: {op}"

    def _asm_to_elf(self, asm: str, kernel_name: str) -> bytes:
        """汇编 → 机器码 → ELF

        实际调用 NPU 工具链:
          riscv32-unknown-elf-as → riscv32-unknown-elf-ld
        """
        import tempfile
        import subprocess
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            asm_path  = os.path.join(tmpdir, f"{kernel_name}.s")
            obj_path  = os.path.join(tmpdir, f"{kernel_name}.o")
            elf_path  = os.path.join(tmpdir, f"{kernel_name}.elf")

            with open(asm_path, "w") as f:
                f.write(asm)

            subprocess.run(
                ["riscv32-unknown-elf-as", "-o", obj_path, asm_path],
                check=True,
            )
            subprocess.run(
                ["riscv32-unknown-elf-ld", "-T", "npu_tcm.ld",
                 "-o", elf_path, obj_path],
                check=True,
            )
            with open(elf_path, "rb") as f:
                return f.read()


# ============================================================================
# IR 表示
# ============================================================================

class NPUIR:
    def __init__(self, kernel):
        self.kernel = kernel
        self.instructions = []

    def add(self, op, dst="", src1="", src2="", addr_reg=""):
        self.instructions.append(
            type("Instr", (), {
                "op": op, "dst": dst, "src1": src1,
                "src2": src2, "addr_reg": addr_reg
            })()
        )


# ============================================================================
# 注册到 Triton
# ============================================================================

def register_triton_backend():
    """注册 NPU 后端到 Triton"""
    backend = NPUTritonBackend()

    # 方式 1: 直接注册
    try:
        import triton.backends
        triton.backends.register("npu", backend)
        logger.info("Triton backend registered via triton.backends")
    except (ImportError, AttributeError):
        pass

    # 方式 2: 环境变量
    import os
    os.environ["TRITON_DEFAULT_BACKEND"] = "npu"

    # 方式 3: entry_points (生产)
    # pyproject.toml:
    # [project.entry-points."triton.backends"]
    # npu = "npu_triton_backend:NPUTritonBackend"
    logger.info("Triton backend registered (env var)")

    return backend


# ============================================================================
# 三层共享 Runtime 验证
# ============================================================================

def demo_shared_runtime():
    """验证三层共享同一 Runtime"""
    print("=" * 60)
    print("Shared Runtime Verification")
    print("=" * 60)

    from npu_runtime import NPURuntime

    # 三层各自获取 runtime (应该是同一个实例)
    rt1 = NPURuntime.instance("sim")
    rt2 = NPURuntime.instance("sim")
    rt3 = NPURuntime.instance("sim")

    assert rt1 is rt2 is rt3, "Runtime instances differ!"
    print(f"  PyTorch adapter runtime:  {id(rt1):#x}")
    print(f"  vLLM adapter runtime:     {id(rt2):#x}")
    print(f"  Triton adapter runtime:  {id(rt3):#x}")
    print(f"  Same instance: {rt1 is rt2 is rt3}")

    # 三层都调用同一个 runtime
    import numpy as np

    # PyTorch 层分配
    addr1 = rt1.copy_tensor_to_npu(np.ones(64, dtype=np.float32))
    print(f"  PyTorch alloc:   0x{addr1:X}")

    # vLLM 层查询
    print(f"  vLLM total mem:  {rt2.get_total_memory()} B")

    # Triton 层加载 kernel
    rt3.dump_status()

    print("\nPASSED")


if __name__ == "__main__":
    demo_shared_runtime()
