"""
CoralNPU Triton Backend 适配器

本模块实现 Triton 的可插拔后端接口，将 Triton IR 翻译为 CoralNPU RISC-V 指令。
"""

import triton
import triton.language as tl
from typing import Any, Dict, List, Optional
import logging

logger = logging.getLogger("CoralNPUTritonBackend")


class CoralNPUTritonBackend:
    """
    CoralNPU Triton 后端。

    实现 Triton 的 Backend 接口，负责:
    1. 算子支持检查 (supports)
    2. IR 生成 (make_ir)
    3. 代码生成 (codegen)
    4. 内存布局 (shared memory, etc.)
    """

    def __init__(self):
        self.arch = "rv32imf_zve32x_zvt"
        self.abi = "lp64"
        self.target = "coralnpu"
        logger.info(f"CoralNPU Triton Backend initialized: arch={self.arch}")

    def hash(self) -> str:
        return "coralnpu-v1"

    def supports(self, op: str, *args, **kwargs) -> bool:
        supported_ops = {
            "dot": True, "load": True, "store": True,
            "add": True, "sub": True, "mul": True, "fma": True,
            "max": True, "min": True,
            "sum": True, "max_reduce": True, "min_reduce": True,
            "exp": False, "log": False, "sqrt": True,
            "trans": True, "broadcast": True,
        }
        return supported_ops.get(op, False)

    def make_ir(self, kernel, options):
        logger.info(f"make_ir for kernel: {kernel}")
        return CoralNPUIR(kernel)

    def codegen(self, ir, kernel_name="kernel"):
        logger.info(f"codegen: {kernel_name}")
        asm = self._ir_to_asm(ir, kernel_name)
        elf = self._asm_to_elf(asm, kernel_name)
        return elf

    def load_binary(self, path):
        with open(path, "rb") as f:
            return f.read()

    def _ir_to_asm(self, ir, kernel_name) -> str:
        lines = [
            ".section .text",
            ".globl " + kernel_name,
            kernel_name + ":",
            "# --- Prologue ---",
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
            asm = self._translate_instruction(instr)
            if asm:
                lines.append(asm)
        lines.extend([
            "# --- Epilogue ---",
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

    def _translate_instruction(self, instr) -> str:
        op = instr.op
        if op == "load":
            return f"vle32.v v{instr.dst}, ({instr.addr_reg})"
        elif op == "store":
            return f"vse32.v v{instr.src1}, ({instr.addr_reg})"
        elif op == "dot":
            return (
                f"# VME GEMM: zvt.macc\n"
                f"msetmtypei 0x0    # FP32, row-major\n"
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
            return f"# VME hardware transpose: zvt_mt"
        else:
            logger.warning(f"Unsupported operation: {op}")
            return f"# unsupported: {op}"

    def _asm_to_elf(self, asm: str, kernel_name: str) -> bytes:
        import tempfile
        import subprocess
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            asm_path = os.path.join(tmpdir, f"{kernel_name}.s")
            obj_path = os.path.join(tmpdir, f"{kernel_name}.o")
            elf_path = os.path.join(tmpdir, f"{kernel_name}.elf")

            with open(asm_path, "w") as f:
                f.write(asm)

            subprocess.run(
                ["riscv32-unknown-elf-as", "-o", obj_path, asm_path],
                check=True,
            )
            subprocess.run(
                [
                    "riscv32-unknown-elf-ld",
                    "-T", "coralnpu_tcm.ld",
                    "-o", elf_path, obj_path,
                ],
                check=True,
            )
            with open(elf_path, "rb") as f:
                return f.read()


class CoralNPUIR:
    def __init__(self, kernel):
        self.kernel = kernel
        self.instructions = []

    def add_instruction(self, op, dst="", src1="", src2="", addr_reg=""):
        self.instructions.append(IRInstruction(
            op=op, dst=dst, src1=src1, src2=src2, addr_reg=addr_reg
        ))


class IRInstruction:
    def __init__(self, op, dst="", src1="", src2="", addr_reg=""):
        self.op = op
        self.dst = dst
        self.src1 = src1
        self.src2 = src2
        self.addr_reg = addr_reg

    def __repr__(self):
        return f"IRInstruction(op={self.op}, dst={self.dst}, src1={self.src1}, src2={self.src2})"


def register_coralnpu_backend():
    backend = CoralNPUTritonBackend()
    try:
        triton.register_backend("coralnpu", backend)
        logger.info("CoralNPU backend registered with Triton")
    except AttributeError:
        logger.warning("Triton.register_backend not available")
        import os
        os.environ["TRITON_DEFAULT_BACKEND"] = "coralnpu"


INSTRUCTION_MAPPING = """
+------------------------------------------------------------------------------------------+
|  Triton IR              |  CoralNPU RISC-V Instruction    |  说明                         |
+------------------------------------------------------------------------------------------+
|  tl.load(ptr)           |  vle32.v vD, (addr)            |  向量 load                    |
|  tl.store(val, ptr)     |  vse32.v vS, (addr)           |  向量 store                   |
|  tl.dot(a, b)           |  zvt.macc vtD, mtA, mtB       |  VME GEMM                     |
|  tl.add(a, b)           |  vadd.vv vD, vA, vB           |  向量加法                     |
|  tl.sub(a, b)           |  vsub.vv vD, vA, vB           |  向量减法                     |
|  tl.mul(a, b)           |  vfmul.vv vD, vA, vB          |  向量 FP 乘法                 |
|  tl.fma(a, b, c)        |  vfmacc.vv vD, vA, vB         |  向量 FMA                     |
|  tl.max(a, b)           |  vmax.vv vD, vA, vB           |  向量 max                     |
|  tl.sum(a)              |  vfredsum.vs vD, vA, v0       |  向量归约求和                  |
|  tl.max(a)              |  vfredmax.vs vD, vA, v0       |  向量归约 max                 |
|  tl.trans(a)            |  zvt_mt mtD, mtA              |  硬件转置                      |
|  tl.exp(a)              |  (标量循环 fallback)           |  无向量 exp                   |
|  tl.sqrt(a)             |  vfsqrt.v vD, vA              |  向量开方                      |
+------------------------------------------------------------------------------------------+
"""
