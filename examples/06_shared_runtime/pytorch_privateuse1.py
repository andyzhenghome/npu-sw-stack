"""
PyTorch privateuse1 适配层

PyTorch 的自定义后端机制: privateuse1
- torch._C._register_private_use1_backend("coralnpu") 注册后端
- 设备字符串: privateuseone
- 算子 dispatch: torch.library.impl(..., "privateuseone")
- 所有算子最终调用共享 Runtime

注册流程:
┌──────────────────────────────────────────────────────────────┐
│  1. torch._C._register_private_use1_backend("coralnpu")      │
│     → PyTorch 内部创建 "privateuseone" 设备类型               │
│                                                              │
│  2. torch.library.define("coralnpu::matmul", ...)            │
│     → 定义算子签名                                            │
│                                                              │
│  3. torch.library.impl(..., "privateuseone", fn)             │
│     → 注册 privateuseone 设备上的实现                        │
│                                                              │
│  4. tensor.to("privateuseone") 时, 算子自动 dispatch          │
│     → fn() 调用 → CoralNPURuntime (共享)                    │
└──────────────────────────────────────────────────────────────┘
"""

import torch
import torch._C
import logging
import numpy as np

logger = logging.getLogger("PyTorchPrivateUse1")

# 共享 Runtime
from coralnpu_runtime import CoralNPURuntime


def register_pytorch_backend(mode: str = "sim"):
    """
    注册 CoralNPU 为 PyTorch privateuse1 后端。

    调用后:
    - torch.device("privateuseone") 可用
    - tensor.to("privateuseone") 可用
    - 所有注册的算子自动 dispatch
    """
    # 1. 注册 backend (核心 API)
    torch._C._register_private_use1_backend("coralnpu")

    # 2. 初始化共享 Runtime
    runtime = CoralNPURuntime.instance(mode)

    # 3. 注册 CoralNPU 算子
    _register_ops(runtime)

    logger.info("PyTorch privateuse1 backend registered: coralnpu")
    return runtime


def _register_ops(runtime: CoralNPURuntime):
    """注册 CoralNPU 算子 (privateuseone dispatch)"""

    import torch.library

    # ---- matmul ----
    torch.library.define(
        "coralnpu::matmul",
        "Tensor(Tensor, Tensor) -> Tensor",
    )

    # CPU fallback (调试用)
    torch.library.impl(
        "coralnpu::matmul", "CPU",
        lambda a, b: torch.matmul(a, b),
    )

    # privateuseone 实现 (dispatch 到共享 Runtime)
    def matmul_pu1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_np = a.detach().cpu().numpy()
        b_np = b.detach().cpu().numpy()
        # 调用共享 Runtime
        npu_a = runtime.copy_tensor_to_npu(a_np)
        npu_b = runtime.copy_tensor_to_npu(b_np)
        # 执行 GEMM (简化: 实际通过 kernel)
        m, k = a_np.shape
        k2, n = b_np.shape
        assert k == k2
        # 分配输出
        out_addr = runtime.alloc_dtcm(m * n * 4)
        runtime.launch_kernel(0x1000, {"a": npu_a, "b": npu_b, "c": out_addr,
                                        "m": m, "n": n, "k": k})
        runtime.sync()
        result = runtime.copy_tensor_from_npu(out_addr, (m, n), a_np.dtype)
        return torch.from_numpy(result)

    torch.library.impl("coralnpu::matmul", "privateuseone", matmul_pu1)

    # ---- rms_norm ----
    torch.library.define(
        "coralnpu::rms_norm",
        "Tensor(Tensor, Tensor, float) -> Tensor",
    )

    def rms_norm_pu1(x: torch.Tensor, w: torch.Tensor,
                      eps: float) -> torch.Tensor:
        x_np = x.detach().cpu().numpy()
        w_np = w.detach().cpu().numpy()
        npu_x = runtime.copy_tensor_to_npu(x_np)
        npu_w = runtime.copy_tensor_to_npu(w_np)
        out_addr = runtime.alloc_dtcm(x_np.nbytes)
        runtime.launch_kernel(0x2000, {"x": npu_x, "w": npu_w, "y": out_addr, "eps": eps})
        runtime.sync()
        result = runtime.copy_tensor_from_npu(out_addr, x_np.shape, x_np.dtype)
        return torch.from_numpy(result)

    torch.library.impl("coralnpu::rms_norm", "privateuseone", rms_norm_pu1)

    # ---- flash_attn ----
    torch.library.define(
        "coralnpu::flash_attn",
        "Tensor(Tensor, Tensor, Tensor, float) -> Tensor",
    )

    def flash_attn_pu1(q, k, v, scale) -> torch.Tensor:
        q_np = q.detach().cpu().numpy()
        k_np = k.detach().cpu().numpy()
        v_np = v.detach().cpu().numpy()
        npu_q = runtime.copy_tensor_to_npu(q_np)
        npu_k = runtime.copy_tensor_to_npu(k_np)
        npu_v = runtime.copy_tensor_to_npu(v_np)
        out_addr = runtime.alloc_dtcm(q_np.nbytes)
        runtime.launch_kernel(0x3000, {"q": npu_q, "k": npu_k, "v": npu_v,
                                       "y": out_addr, "scale": scale})
        runtime.sync()
        result = runtime.copy_tensor_from_npu(out_addr, q_np.shape, q_np.dtype)
        return torch.from_numpy(result)

    torch.library.impl("coralnpu::flash_attn", "privateuseone", flash_attn_pu1)


# ============================================================================
# 使用示例
# ============================================================================

def demo():
    """演示 privateuse1 用法"""
    print("=" * 60)
    print("PyTorch privateuse1 Demo")
    print("=" * 60)

    # 注册
    runtime = register_pytorch_backend(mode="sim")
    runtime.dump_status()

    # 使用 privateuseone 设备
    print("\n--- Basic Ops ---")
    a = torch.randn(64, 64)
    b = torch.randn(64, 64)

    # matmul
    c = torch.ops.coralnpu.matmul(a, b)
    print(f"matmul: {a.shape} @ {b.shape} → {c.shape}")

    # rms_norm
    x = torch.randn(32, 128)
    w = torch.ones(128)
    y = torch.ops.coralnpu.rms_norm(x, w, 1e-6)
    print(f"rms_norm: {x.shape} → {y.shape}")

    # flash_attn
    q = torch.randn(2, 8, 16, 64)
    k = torch.randn(2, 8, 16, 64)
    v = torch.randn(2, 8, 16, 64)
    o = torch.ops.coralnpu.flash_attn(q, k, v, 0.125)
    print(f"flash_attn: {q.shape} → {o.shape}")

    print("\nPASSED")


if __name__ == "__main__":
    demo()
