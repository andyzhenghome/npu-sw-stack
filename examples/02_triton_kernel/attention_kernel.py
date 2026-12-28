"""
Triton Flash Attention Kernel

Flash Attention 是 LLM 推理的核心算子。 本示例演示如何用 Triton 编写
Flash Attention 内核，以及如何映射到 NPU 的 RVV 向量指令。
"""

import torch
import triton
import triton.language as tl
import math


def _has_triton_driver() -> bool:
    """Triton kernel 需要真实的 GPU 驱动; 纯 CPU 机器上返回 False"""
    try:
        from triton.runtime import driver
        driver.active.get_current_device()
        return True
    except Exception:  # noqa: BLE001 (无驱动时 triton 抛 RuntimeError)
        return False


# ============================================================================
# Flash Attention Kernel (在线 softmax, 避免 materialize N×N attention matrix)
# ============================================================================

@triton.jit
def flash_attention_kernel(
    q_ptr,    # [B, H, N, D] query
    k_ptr,    # [B, H, N, D] key
    v_ptr,    # [B, H, N, D] value
    o_ptr,    # [B, H, N, D] output
    sm_scale, # 1/sqrt(D)
    stride_qb, stride_qh, stride_qn, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_on, stride_od,
    # 编译时常量
    BLOCK_M: tl.constexpr,   # query block size (e.g. 64)
    BLOCK_N: tl.constexpr,   # key/value block size (e.g. 64)
    HEAD_DIM: tl.constexpr,  # head dimension (e.g. 64 or 128)
):
    """
    Flash Attention Kernel。

    核心思想:
    - 将 Q 分成 BLOCK_M 的块, KV 分成 BLOCK_N 的块
    - 对每个 Q 块, 遍历所有 KV 块
    - 在线维护 running max (m) 和 running sum (l)
    - 避免在 HBM 中 materialize 完整的 N×N attention matrix

    NPU 映射:
    - Q × K^T (GEMM) → zvt.macc (VME 矩阵引擎)
    - softmax (在线) → vfredmax + vfredsum (向量归约)
    - P × V (GEMM) → zvt.macc (VME 矩阵引擎)
    """
    # 1. 获取 block 坐标
    start_id = tl.program_id(0)
    b = tl.program_id(1)  # batch
    h = tl.program_id(2)  # head

    # Q 块坐标
    q_block_id = start_id
    offs_m = q_block_id * BLOCK_M + tl.arange(0, BLOCK_M)  # [BLOCK_M]
    offs_d = tl.arange(0, HEAD_DIM)                          # [HEAD_DIM]

    # Q 指针
    q_ptrs = q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qn + offs_d[None, :]
    q = tl.load(q_ptrs)  # [BLOCK_M, HEAD_DIM]

    # 2. 初始化 running max 和 sum
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)  # running max
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)                 # running sum
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)        # output accumulator

    # 3. 遍历 KV 块
    for start_n in range(0, tl.cdiv(N, BLOCK_N)):
        offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [BLOCK_N]

        # 加载 K 块: [BLOCK_N, HEAD_DIM]
        k_ptrs = k_ptr + b * stride_kb + h * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :]
        k = tl.load(k_ptrs)

        # 加载 V 块: [BLOCK_N, HEAD_DIM]
        v_ptrs = v_ptr + b * stride_vb + h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :]
        v = tl.load(v_ptrs)

        # 4. 计算 Q × K^T: [BLOCK_M, BLOCK_N]
        qk = tl.dot(q, tl.trans(k)) * sm_scale

        # 5. 在线 softmax
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))  # new running max
        p = tl.exp(qk - m_ij[:, None])              # exp(qk - new_max)

        # 6. 更新 running sum 和 output
        alpha = tl.exp(m_i - m_ij)                  # correction factor
        l_i = l_i * alpha + tl.sum(p, axis=1)        # new running sum
        acc = acc * alpha[:, None]                   # rescale accumulator

        # 7. acc += P × V: [BLOCK_M, HEAD_DIM]
        acc += tl.dot(p, v)

        # 8. 更新 running max
        m_i = m_ij

    # 9. 归一化并存储
    acc = acc / l_i[:, None]
    o_ptrs = o_ptr + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_on + offs_d[None, :]
    tl.store(o_ptrs, acc)


# ============================================================================
# Flash Attention Wrapper
# ============================================================================

def flash_attention_triton(
    q: torch.Tensor,   # [B, H, N, D]
    k: torch.Tensor,   # [B, H, N, D]
    v: torch.Tensor,   # [B, H, N, D]
) -> torch.Tensor:
    """Flash Attention 的 Triton wrapper"""
    B, H, N, D = q.shape
    sm_scale = 1.0 / math.sqrt(D)

    o = torch.empty_like(q)

    BLOCK_M = 64
    BLOCK_N = 64
    HEAD_DIM = D

    grid = (triton.cdiv(N, BLOCK_M), B, H)

    flash_attention_kernel[grid](
        q, k, v, o, sm_scale,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=HEAD_DIM,
    )

    return o


# ============================================================================
# NPU Flash Attention Backend 映射
# ============================================================================

FLASH_ATTN_NPU_MAPPING = """
Flash Attention 在 NPU 上的指令映射:

┌─────────────────────────────────────────────────────────────────────┐
│  Triton IR 操作              │  NPU 指令                      │
├─────────────────────────────────────────────────────────────────────┤
│  q = tl.load(q_ptrs)        │  vle32.v v0, (q_addr)              │
│  k = tl.load(k_ptrs)        │  vle32.v v1, (k_addr)              │
│  v = tl.load(v_ptrs)        │  vle32.v v2, (v_addr)              │
│  qk = tl.dot(q, k^T)       │  zvt.macc vt0, mt0, mt1            │
│         (GEMM)              │  (VME 矩阵引擎: Q×K^T)              │
│  m_ij = tl.max(qk)          │  vfredmax.vs v3, v0, v3            │
│  p = tl.exp(qk - m_ij)     │  (标量循环: exp 无向量指令)         │
│  acc += tl.dot(p, v)       │  zvt.macc vt1, mt2, mt3            │
│         (GEMM)              │  (VME 矩阵引擎: P×V)               │
│  l_i = tl.sum(p)            │  vfredsum.vs v4, v2, v4            │
│  acc = acc / l_i            │  (标量除法)                         │
│  o = tl.store(o_ptrs, acc) │  vse32.v v5, (o_addr)              │
└─────────────────────────────────────────────────────────────────────┘

注意事项:
1. tl.trans(k) (转置): NPU VME 支持硬件转置 (zvt_mt), 无需软件转置
2. tl.exp: RISC-V 无向量 exp 指令, 使用标量循环或查表法
3. 在线 softmax 的 correction factor (alpha) 需要标量运算
4. 分块大小 BLOCK_M/BLOCK_N 应匹配 VME tile 大小 (推荐 64×64 或 128×128)
"""


# ============================================================================
# 测试
# ============================================================================

def test_flash_attention():
    """测试 Flash Attention"""
    print("=" * 60)
    print("Test: Flash Attention")
    print("=" * 60)

    try:
        import triton  # noqa: F401
    except ImportError:
        print("SKIP: Triton not installed")
        print("\nFlash Attention NPU mapping:")
        print(FLASH_ATTN_NPU_MAPPING)
        return

    if not _has_triton_driver():
        print("SKIP: 没有可用的 Triton 驱动 (kernel 需要 NVIDIA/AMD GPU)")
        print("\nFlash Attention NPU mapping:")
        print(FLASH_ATTN_NPU_MAPPING)
        return

    B, H, N, D = 1, 4, 128, 64
    q = torch.randn(B, H, N, D, dtype=torch.float16)
    k = torch.randn(B, H, N, D, dtype=torch.float16)
    v = torch.randn(B, H, N, D, dtype=torch.float16)

    o_triton = flash_attention_triton(q, k, v)

    # PyTorch 参考
    scale = 1.0 / math.sqrt(D)
    attn = torch.softmax(q.float() @ k.float().transpose(-2, -1) * scale, dim=-1)
    o_ref = (attn @ v.float()).half()

    diff = (o_triton - o_ref).abs().max().item()
    print(f"Max diff: {diff:.6f}")
    assert diff < 1e-2
    print("PASSED ✓")


if __name__ == "__main__":
    test_flash_attention()
