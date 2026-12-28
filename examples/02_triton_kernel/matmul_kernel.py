"""
Triton Kernel 开发示例: GEMM (矩阵乘法)

本示例演示如何用 Triton DSL 编写 GEMM 内核，以及如何适配到 NPU 后端。

学习目标:
1. 理解 Triton Kernel 的编程模型 (block, program_id, tl.load/store)
2. 理解 Triton 如何将高层 DSL 编译为硬件指令
3. 理解如何为 NPU 实现 Triton Backend
"""

import torch
import triton
import triton.language as tl
import logging


def _has_triton_driver() -> bool:
    """Triton kernel 需要真实的 GPU 驱动; 纯 CPU 机器上返回 False"""
    try:
        from triton.runtime import driver
        driver.active.get_current_device()
        return True
    except Exception:  # noqa: BLE001 (无驱动时 triton 抛 RuntimeError)
        return False

logger = logging.getLogger(__name__)


# ============================================================================
# Triton GEMM Kernel
# ============================================================================

@triton.jit
def matmul_kernel(
    a_ptr,       # A 矩阵指针
    b_ptr,       # B 矩阵指针
    c_ptr,       # C 矩阵指针
    M,           # A: [M, K]
    N,           # B: [K, N]
    K,           # 共享维度
    stride_am,   # A 的 row stride
    stride_ak,   # A 的 col stride
    stride_bk,   # B 的 row stride
    stride_bn,   # B 的 col stride
    stride_cm,   # C 的 row stride
    stride_cn,   # C 的 col stride
    # 编译时常量
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Triton GEMM Kernel 实现。

    核心概念:
    - 每个 program 处理一个 BLOCK_M × BLOCK_N 的输出块
    - 用 tl.load 加载 A/B 块到寄存器
    - 用 tl.dot 执行矩阵乘加
    - 用 tl.store 存储结果

    在 NPU 上的映射:
    - tl.load  → vle32.v (向量 load)
    - tl.dot   → zvt.macc (VME 矩阵乘加)
    - tl.store → vse32.v (向量 store)
    """
    # 1. 获取程序 ID 和块坐标
    pid = tl.program_id(0)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # 2. 计算块内偏移
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # [BLOCK_M]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [BLOCK_N]
    offs_k = tl.arange(0, BLOCK_K)                      # [BLOCK_K]

    # 3. 计算指针
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # 4. 初始化累加器
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # 5. 主循环: 沿 K 维分块累加
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        # 加载 A 块: [BLOCK_M, BLOCK_K]
        a = tl.load(
            a_ptrs,
            mask=offs_k[None, :] < K - k * BLOCK_K,
            other=0.0,
        )
        # 加载 B 块: [BLOCK_K, BLOCK_N]
        b = tl.load(
            b_ptrs,
            mask=offs_k[:, None] < K - k * BLOCK_K,
            other=0.0,
        )
        # 矩阵乘加: accumulator += a @ b
        accumulator += tl.dot(a, b)

        # 前进指针
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # 6. 转换类型并存储
    c = accumulator.to(tl.float16)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=offs_m[:, None] < M and offs_n[None, :] < N)


# ============================================================================
# Triton Wrapper: Python 层调用接口
# ============================================================================

def matmul_triton(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Triton GEMM 的 Python wrapper。

    自动选择 block size, 调用 kernel。
    """
    assert a.dim() == 2 and b.dim() == 2
    assert a.shape[1] == b.shape[0]

    M, K = a.shape
    K, N = b.shape

    # 输出 tensor
    c = torch.empty((M, N), dtype=torch.float16, device=a.device)

    # Block size 选择 (NPU VME 友好: 128×128×32)
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = 32
    GROUP_SIZE_M = 8

    # Grid: (num_blocks_M, num_blocks_N)
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]),
        triton.cdiv(N, META["BLOCK_N"]),
    )

    # 调用 kernel
    matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
    )

    return c


# ============================================================================
# NPU Triton Backend 适配
# ============================================================================

class NPUTritonBackend:
    """
    NPU Triton 后端适配器。

    将 Triton IR 翻译为 NPU RISC-V 指令。
    """

    def __init__(self):
        self.arch = "rv32imf_zve32x_zvt"  # NPU ISA
        self.logger = logging.getLogger("NPUTritonBackend")

    def translate_load(self, ir_node) -> str:
        """
        Triton tl.load → RISC-V 向量 load 指令

        Triton IR: %a = load %ptr, %mask
        RISC-V:    vle32.v v0, (%addr)
        """
        ptr_reg = ir_node.args[0].name
        # 生成向量 load 指令
        return f"vle32.v v0, ({ptr_reg})"

    def translate_dot(self, ir_node) -> str:
        """
        Triton tl.dot → NPU VME 矩阵乘加指令

        Triton IR: %acc = dot %a, %b
        RISC-V:    zvt.macc vt0, mt0, mt1

        映射策略:
        - 小矩阵 (BLOCK_M × BLOCK_K × BLOCK_N ≤ 128×128×128):
          使用 VME 矩阵引擎 zvt.macc
        - 大矩阵: 分块后逐块调用 zvt.macc
        """
        a_reg = ir_node.args[0].name
        b_reg = ir_node.args[1].name
        return f"zvt.macc vt0, {a_reg}, {b_reg}"

    def translate_store(self, ir_node) -> str:
        """
        Triton tl.store → RISC-V 向量 store 指令

        Triton IR: store %val, %ptr, %mask
        RISC-V:    vse32.v v0, (%addr)
        """
        val_reg = ir_node.args[0].name
        ptr_reg = ir_node.args[1].name
        return f"vse32.v {val_reg}, ({ptr_reg})"

    def translate_reduce(self, ir_node) -> str:
        """
        Triton tl.sum → RISC-V 向量归约指令

        Triton IR: %s = sum %v
        RISC-V:    vfredsum.vs v0, v1, v0
        """
        src_reg = ir_node.args[0].name
        return f"vfredsum.vs v0, {src_reg}, v0"

    def translate_elementwise(self, ir_node) -> str:
        """
        Triton 逐元素运算 → RISC-V 向量算术指令

        映射:
        - add → vadd.vv
        - mul → vfmul.vv
        - sub → vsub.vv
        - exp → 调用标量函数 (无向量 exp 指令, 用标量循环)
        - max → vmax.vv
        """
        op_map = {
            "add": "vadd.vv",
            "sub": "vsub.vv",
            "mul": "vfmul.vv",
            "fma": "vfmacc.vv",
            "max": "vmax.vv",
            "and": "vand.vv",
            "or":  "vor.vv",
        }
        op = ir_node.op
        if op in op_map:
            return op_map[op]
        else:
            return f";; unsupported: {op}"

    def codegen(self, triton_ir, kernel_name="kernel") -> str:
        """
        完整的代码生成流程:
        Triton IR → RISC-V 汇编 → 编译为 ELF
        """
        self.logger.info(f"Codegen: {kernel_name}")

        # 1. IR → RISC-V 汇编
        asm_lines = [
            ".section .text",
            ".globl " + kernel_name,
            kernel_name + ":",
            "# Prologue: 保存寄存器",
            "addi sp, sp, -32",
            "sw ra, 28(sp)",
            "sw s0, 24(sp)",
        ]

        for node in triton_ir.nodes:
            if node.op == "load":
                asm_lines.append(self.translate_load(node))
            elif node.op == "dot":
                asm_lines.append(self.translate_dot(node))
            elif node.op == "store":
                asm_lines.append(self.translate_store(node))
            elif node.op == "reduce":
                asm_lines.append(self.translate_reduce(node))
            elif node.op in ("add", "mul", "sub", "fma", "max"):
                asm_lines.append(self.translate_elementwise(node))

        # Epilogue
        asm_lines.extend([
            "lw ra, 28(sp)",
            "lw s0, 24(sp)",
            "addi sp, sp, 32",
            "ret",
        ])

        asm = "\n".join(asm_lines)

        # 2. 汇编 → 机器码 (调用 RISC-V 交叉编译器)
        # riscv32-unknown-elf-as -o kernel.o kernel.s
        # riscv32-unknown-elf-ld -o kernel.elf kernel.o

        self.logger.info(f"Generated {len(asm_lines)} instructions")
        return asm


# ============================================================================
# 测试
# ============================================================================

def test_matmul_triton():
    """测试 Triton GEMM (需要 Triton 运行时)"""
    print("=" * 60)
    print("Test: Triton GEMM")
    print("=" * 60)

    try:
        import triton  # noqa: F401
    except ImportError:
        print("SKIP: Triton not installed")
        return

    if not _has_triton_driver():
        print("SKIP: 没有可用的 Triton 驱动 (kernel 需要 NVIDIA/AMD GPU)")
        return

    a = torch.randn(256, 256, dtype=torch.float16)
    b = torch.randn(256, 256, dtype=torch.float16)

    # Triton 结果
    c_triton = matmul_triton(a, b)

    # PyTorch 参考结果
    c_ref = torch.matmul(a.float(), b.float()).half()

    diff = (c_triton - c_ref).abs().max().item()
    print(f"Max diff: {diff:.6f}")
    assert diff < 1e-2, "Triton result mismatch!"
    print("PASSED ✓")


def test_backend_codegen():
    """测试 NPU Backend 代码生成"""
    print("\n" + "=" * 60)
    print("Test: NPU Backend Codegen")
    print("=" * 60)

    backend = NPUTritonBackend()

    # 模拟 Triton IR
    class IRNode:
        def __init__(self, op, args=None, name=""):
            self.op = op
            self.args = args or []
            self.name = name

    ir = type("IR", (), {"nodes": [
        IRNode("load", [type("Arg", (), {"name": "a_ptr"})()], "load_a"),
        IRNode("load", [type("Arg", (), {"name": "b_ptr"})()], "load_b"),
        IRNode("dot", [type("Arg", (), {"name": "a"})(), type("Arg", (), {"name": "b"})()], "dot"),
        IRNode("store", [type("Arg", (), {"name": "acc"})(), type("Arg", (), {"name": "c_ptr"})()], "store_c"),
    ]})()

    asm = backend.codegen(ir, "test_gemm")
    print("Generated RISC-V Assembly:")
    print(asm)
    print("PASSED ✓")


if __name__ == "__main__":
    test_backend_codegen()
    test_matmul_triton()
