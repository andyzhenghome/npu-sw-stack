"""
NPU 运行时适配层 (兼容接口)

历史上这里实现了一套独立的仿真/硬件 runtime (`NPUSimRuntime` /
`NPUHWRuntime`), 与 `runtime/npu_runtime.py` 重复。本仓库的架构是
"三层框架共享一套 Runtime", 因此这里改为对统一 `NPURuntime` 的薄适配,
只保留旧名字, 避免上层代码再出现第二套 runtime。

    NPUSimRuntime  -> NPURuntime.instance("sim")
    NPUHWRuntime   -> NPURuntime.instance("hw")

新代码请直接使用 `npu_runtime.NPURuntime`。
"""

import os
import sys

import numpy as np

# 统一 Runtime 位于 <repo>/runtime
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO_ROOT, "runtime"))

from npu_runtime import NPURuntime  # noqa: E402


class _RuntimeAdapter:
    """把 NPURuntime 适配成 tensor 级接口 (数据搬运 + 算子)"""

    mode = "sim"

    def __init__(self):
        # 三层共享同一个实例
        self.runtime = NPURuntime.instance(self.mode)

    # ---- 数据搬运 ----

    def copy_to_npu(self, tensor) -> int:
        """Host → LPDDR, 返回 NPU 侧地址"""
        return self.runtime.copy_tensor_to_npu(np.asarray(tensor))

    def copy_from_npu(self, npu_addr: int, shape=None, dtype=np.float32):
        """LPDDR → Host"""
        if shape is None:
            raise ValueError("copy_from_npu() 需要 shape")
        return self.runtime.copy_tensor_from_npu(npu_addr, shape, dtype)

    # ---- 算子 (命令流路径) ----

    def execute_matmul(self, a, b) -> np.ndarray:
        """GEMM: 走 push buffer → RISC-V → CP → Compute Engine"""
        return self.runtime.gemm(np.asarray(a), np.asarray(b))

    def execute_rms_norm(self, x, weight, eps: float = 1e-6) -> np.ndarray:
        """RMSNorm (sim: host 参考实现, 硬件上由 RVV 引擎执行)"""
        x = np.asarray(x, dtype=np.float32)
        weight = np.asarray(weight, dtype=np.float32)
        variance = np.mean(x ** 2, axis=-1, keepdims=True)
        return (x / np.sqrt(variance + eps) * weight).astype(np.float32)

    def execute_flash_attn(self, q, k, v, scale: float) -> np.ndarray:
        """Flash Attention (sim: host 参考实现, 硬件上由 VME + RVV 执行)"""
        q = np.asarray(q, dtype=np.float32)
        k = np.asarray(k, dtype=np.float32)
        v = np.asarray(v, dtype=np.float32)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
        scores -= scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores)
        weights /= weights.sum(axis=-1, keepdims=True)
        return np.matmul(weights, v).astype(np.float32)


class NPUSimRuntime(_RuntimeAdapter):
    """仿真模式 (纯 Python)"""
    mode = "sim"


class NPUHWRuntime(_RuntimeAdapter):
    """真实硬件模式 (PCIe DMA)"""
    mode = "hw"
