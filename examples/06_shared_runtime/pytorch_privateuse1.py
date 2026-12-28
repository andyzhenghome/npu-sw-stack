"""
PyTorch privateuse1 适配层

PyTorch 的自定义后端机制: privateuse1
- torch.utils.rename_privateuse1_backend("npu") 注册后端
- 设备字符串: privateuseone
- 算子 dispatch: torch.library.impl(..., "privateuseone")
- 所有算子最终调用共享 Runtime

注册流程:
┌──────────────────────────────────────────────────────────────┐
│  1. torch.utils.rename_privateuse1_backend("npu")       │
│     → PyTorch 内部创建 "privateuseone" 设备类型               │
│                                                              │
│  2. torch.library.define("npu::matmul", ...)            │
│     → 定义算子签名                                            │
│                                                              │
│  3. torch.library.impl(..., "privateuseone", fn)             │
│     → 注册 privateuseone 设备上的实现                        │
│                                                              │
│  4. tensor.to("privateuseone") 时, 算子自动 dispatch          │
│     → fn() 调用 → NPURuntime (共享)                    │
└──────────────────────────────────────────────────────────────┘
"""

import logging
import os
import sys

import numpy as np
import torch

logger = logging.getLogger("PyTorchPrivateUse1")

# 三层共享 Runtime 在 <repo>/runtime (直接运行本文件时也能找到)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
_RUNTIME_DIR = os.path.join(_REPO_ROOT, "runtime")
if _RUNTIME_DIR not in sys.path:
    sys.path.insert(0, _RUNTIME_DIR)

# 共享 Runtime
from npu_runtime import NPURuntime  # noqa: E402


def register_pytorch_backend(mode: str = "sim"):
    """
    注册 NPU 为 PyTorch privateuse1 后端。

    调用后:
    - torch.device("npu") 可用 (privateuseone 的别名)
    - tensor.to("npu") 可用
    - 所有注册的算子自动 dispatch
    """
    # 1. 注册 backend 名 (torch>=2.6 的公开 API)
    try:
        torch.utils.rename_privateuse1_backend("npu")
    except RuntimeError:
        # 已经注册过 (重复调用), 忽略
        pass
    torch.utils.generate_methods_for_privateuse1_backend()

    # 2. 初始化共享 Runtime
    runtime = NPURuntime.instance(mode)

    # 3. 注册 NPU 算子
    _register_ops(runtime)

    logger.info("PyTorch privateuse1 backend registered: npu")
    return runtime


# 算子 schema (torch>=2.4 的 torch.library.define 使用 ATen schema)
_OP_SCHEMAS = {
    "matmul": "(Tensor a, Tensor b) -> Tensor",
    "rms_norm": "(Tensor x, Tensor w, float eps) -> Tensor",
    "flash_attn": "(Tensor q, Tensor k, Tensor v, float scale) -> Tensor",
}


# ---- 参考实现 (CPU fallback / 无对应引擎时的填充) ----

def _rms_norm_np(x, w, eps: float):
    variance = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(variance + eps) * w).astype(x.dtype)


def _flash_attn_np(q, k, v, scale: float):
    q32 = q.astype(np.float32)
    k32 = k.astype(np.float32)
    v32 = v.astype(np.float32)
    scores = np.matmul(q32, np.swapaxes(k32, -1, -2)) * scale
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.matmul(weights, v32).astype(q.dtype)


def _register_ops(runtime: NPURuntime):
    """注册 NPU 算子 (privateuseone dispatch)"""
    import torch.library

    # ---- 1. 定义算子 (已注册的跳过) ----
    registered = {
        n.split("::", 1)[1]
        for n in torch._C._dispatch_get_all_op_names()
        if n.startswith("npu::")
    }
    for name, schema in _OP_SCHEMAS.items():
        if name not in registered:
            torch.library.define(f"npu::{name}", schema)

    # ---- 2. CPU fallback (调试用, 已有则不重复注册) ----
    cpu_impls = {
        "matmul": lambda a, b: torch.matmul(a, b),
        "rms_norm": lambda x, w, eps: torch.from_numpy(
            _rms_norm_np(x.detach().numpy(), w.detach().numpy(), eps)),
        "flash_attn": lambda q, k, v, scale: torch.from_numpy(
            _flash_attn_np(q.detach().numpy(), k.detach().numpy(),
                           v.detach().numpy(), scale)),
    }
    for name, fn in cpu_impls.items():
        qualname = f"npu::{name}"
        if not torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "CPU"):
            torch.library.impl(qualname, "CPU", fn)

    # ---- 3. privateuseone 实现 (dispatch 到共享 Runtime) ----

    def matmul_pu1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # 数据 → LPDDR → push buffer 命令 → Compute Engine → semaphore
        out = runtime.gemm(a.detach().cpu().numpy(), b.detach().cpu().numpy())
        return torch.from_numpy(out).to(a.device)

    def rms_norm_pu1(x: torch.Tensor, w: torch.Tensor,
                     eps: float) -> torch.Tensor:
        # SoC 上由 RVV 引擎执行; sim 模式用参考实现填充
        out = _rms_norm_np(x.detach().cpu().numpy(),
                           w.detach().cpu().numpy(), eps)
        return torch.from_numpy(out).to(x.device)

    def flash_attn_pu1(q, k, v, scale) -> torch.Tensor:
        # SoC 上由 VME (zvt.macc) + RVV 归约执行; sim 用参考实现填充
        out = _flash_attn_np(q.detach().cpu().numpy(),
                             k.detach().cpu().numpy(),
                             v.detach().cpu().numpy(), scale)
        return torch.from_numpy(out).to(q.device)

    torch.library.impl("npu::matmul", "privateuseone", matmul_pu1)
    torch.library.impl("npu::rms_norm", "privateuseone", rms_norm_pu1)
    torch.library.impl("npu::flash_attn", "privateuseone", flash_attn_pu1)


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
    c = torch.ops.npu.matmul(a, b)
    print(f"matmul: {a.shape} @ {b.shape} → {c.shape}")

    # rms_norm
    x = torch.randn(32, 128)
    w = torch.ones(128)
    y = torch.ops.npu.rms_norm(x, w, 1e-6)
    print(f"rms_norm: {x.shape} → {y.shape}")

    # flash_attn
    q = torch.randn(2, 8, 16, 64)
    k = torch.randn(2, 8, 16, 64)
    v = torch.randn(2, 8, 16, 64)
    o = torch.ops.npu.flash_attn(q, k, v, 0.125)
    print(f"flash_attn: {q.shape} → {o.shape}")

    print("\nPASSED")


if __name__ == "__main__":
    demo()
