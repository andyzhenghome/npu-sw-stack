"""
PyTorch 自定义算子示例: torch.library 注册 + 自定义后端 dispatch

本示例演示如何为 NPU 注册自定义算子，包括:
1. torch.library.define - 定义算子签名
2. torch.library.impl - CPU fallback (调试用)
3. torch.library.impl - NPU 后端 dispatch
4. torch.compile - 图编译与 dispatch 验证
"""

import torch
import torch.library
import logging
import os
import sys

# 三层共享 Runtime (本仓库唯一的 runtime 实现) 在 <repo>/runtime
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO_ROOT, "runtime"))

logger = logging.getLogger(__name__)


# ============================================================================
# Step 1: 定义自定义算子
# ============================================================================

# 定义 matmul 算子签名
# 格式: "namespace::op_name", "(参数类型 a, ...) -> 返回类型"  (torch>=2.4 ATen schema)
torch.library.define(
    "npu::matmul",
    "(Tensor a, Tensor b) -> Tensor"
)

# 定义 rms_norm 算子签名
torch.library.define(
    "npu::rms_norm",
    "(Tensor x, Tensor w, float eps) -> Tensor"
)

# 定义 flash_attention 算子签名
torch.library.define(
    "npu::flash_attn",
    "(Tensor q, Tensor k, Tensor v, float scale) -> Tensor"
)


# ============================================================================
# Step 2: CPU Fallback 实现 (用于调试和验证)
# ============================================================================

def npu_matmul_cpu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """CPU fallback: 用于验证算子逻辑正确性"""
    logger.debug(f"CPU matmul: a.shape={a.shape}, b.shape={b.shape}")
    return torch.matmul(a, b)


def npu_rms_norm_cpu(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """CPU fallback: RMS Normalization"""
    variance = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return (x * weight).to(x.dtype)


def npu_flash_attn_cpu(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    """CPU fallback: Flash Attention"""
    attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn_weights = torch.softmax(attn_weights, dim=-1)
    return torch.matmul(attn_weights, v)


# 注册 CPU fallback
torch.library.impl("npu::matmul", "CPU", npu_matmul_cpu)
torch.library.impl("npu::rms_norm", "CPU", npu_rms_norm_cpu)
torch.library.impl("npu::flash_attn", "CPU", npu_flash_attn_cpu)


# ============================================================================
# Step 3: NPU 后端实现 (dispatch 到 NPU)
# ============================================================================

class NPUDispatcher:
    """
    NPU 算子调度器。

    负责将 PyTorch 算子 dispatch 到 NPU Runtime。
    在仿真模式下，使用 NPU 仿真器；在硬件模式下，使用 PCIe Runtime。
    """

    def __init__(self, mode="sim"):
        """
        Args:
            mode: "sim" 纯 Python 仿真, "qemu"/"hw" 走 PCIe 通路
        """
        self.mode = mode
        self._runtime = None

    @property
    def runtime(self):
        if self._runtime is None:
            # 三层共享同一个 Runtime 实例
            from npu_runtime import NPURuntime
            self._runtime = NPURuntime.instance(self.mode)
        return self._runtime

    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Dispatch matmul 到 NPU。

        完整链路: host tensor → LPDDR → push buffer 命令 → RISC-V → CP
                  → Compute Engine (VME) → semaphore → LPDDR → host
        """
        logger.info(f"Dispatching matmul to NPU ({self.mode})")
        result = self.runtime.gemm(a.detach().cpu().numpy(),
                                   b.detach().cpu().numpy())
        return torch.from_numpy(result)

    def rms_norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        """
        RMSNorm。

        SoC 上由 RVV 引擎执行 (硬件: runtime.rvv_op 提交 kernel);
        sim 模式还没有 RVV 功能模型, 这里用 host 参考实现填充。
        """
        logger.info(f"Dispatching rms_norm to NPU ({self.mode})")
        return npu_rms_norm_cpu(x, weight, eps)

    def flash_attn(self, q, k, v, scale):
        """
        Flash Attention。

        SoC 上由 VME (zvt.macc) + RVV 归约执行;
        sim 模式还没有对应功能模型, 这里用 host 参考实现填充。
        """
        logger.info(f"Dispatching flash_attn to NPU ({self.mode})")
        return npu_flash_attn_cpu(q, k, v, scale)


# 全局 dispatcher 实例
_dispatcher = None


def _get_dispatcher():
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = NPUDispatcher(mode="sim")
    return _dispatcher


def npu_matmul_npu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """NPU 实现: matmul"""
    return _get_dispatcher().matmul(a, b)


def npu_rms_norm_npu(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """NPU 实现: rms_norm"""
    return _get_dispatcher().rms_norm(x, weight, eps)


def npu_flash_attn_npu(q, k, v, scale):
    """NPU 实现: flash_attn"""
    return _get_dispatcher().flash_attn(q, k, v, scale)


# 注册 NPU 后端 ("privateuseone" = privateuse1 的 DispatchKey)
torch.library.impl("npu::matmul", "privateuseone", npu_matmul_npu)
torch.library.impl("npu::rms_norm", "privateuseone", npu_rms_norm_npu)
torch.library.impl("npu::flash_attn", "privateuseone", npu_flash_attn_npu)


# ============================================================================
# Step 4: 自定义 PyTorch 后端 (torch.compile backend)
# ============================================================================

def npu_backend_fn(model: torch.fx.GraphModule, example_inputs):
    """
    torch.compile 的自定义后端函数。

    将 FX 图中的每个算子替换为我们注册的自定义算子。
    """
    logger.info(f"Compiling graph with {len(model.graph.nodes)} nodes")

    for node in model.graph.nodes:
        if node.op == "call_function":
            # 将 torch.matmul 替换为 npu::matmul
            if node.target == torch.matmul:
                with model.graph.inserting_after(node):
                    new_node = model.graph.create_node(
                        "call_function",
                        target=torch.ops.npu.matmul.default,
                        args=node.args,
                    )
                node.replace_all_uses_with(new_node)
                model.graph.erase_node(node)
                logger.debug(f"Replaced torch.matmul → npu::matmul")

    model.graph.lint()
    model.recompile()
    return model


# ============================================================================
# Step 5: 使用示例
# ============================================================================

def test_basic_dispatch():
    """测试基本 dispatch"""
    print("=" * 60)
    print("Test 1: Basic Dispatch")
    print("=" * 60)

    a = torch.randn(128, 128)
    b = torch.randn(128, 128)

    # CPU 结果
    cpu_result = npu_matmul_cpu(a, b)

    # NPU 结果 (仿真)
    npu_result = npu_matmul_npu(a, b)

    # 对比
    diff = (cpu_result - npu_result).abs().max().item()
    print(f"CPU result shape: {cpu_result.shape}")
    print(f"NPU result shape: {npu_result.shape}")
    print(f"Max diff: {diff:.6f}")
    assert diff < 1e-4, "CPU and NPU results differ!"
    print("PASSED ✓")


def test_torch_compile():
    """测试 torch.compile 集成"""
    print("\n" + "=" * 60)
    print("Test 2: torch.compile Integration")
    print("=" * 60)

    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(128, 256)
            self.relu = torch.nn.ReLU()
            self.fc2 = torch.nn.Linear(256, 128)

        def forward(self, x):
            x = self.fc1(x)
            x = self.relu(x)
            x = self.fc2(x)
            return x

    model = SimpleModel()
    x = torch.randn(4, 128)

    # 编译 (使用自定义后端)
    compiled_model = torch.compile(model, backend=npu_backend_fn)

    # 运行
    with torch.no_grad():
        output = compiled_model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print("PASSED ✓")


def test_op_registration():
    """测试算子注册"""
    print("\n" + "=" * 60)
    print("Test 3: Operator Registration")
    print("=" * 60)

    # 列出已注册的 npu 算子 (从 dispatcher 注册表里按 namespace 过滤)
    names = torch._C._dispatch_get_all_op_names()
    ops = sorted(n.split("::", 1)[1] for n in names if n.startswith("npu::"))
    print(f"Registered npu ops: {ops}")

    for op_name in ops:
        op = getattr(torch.ops.npu, op_name)
        print(f"  {op_name}: {op}")

    assert {"matmul", "rms_norm", "flash_attn"} <= set(ops), f"missing ops: {ops}"

    print("PASSED ✓")


if __name__ == "__main__":
    test_basic_dispatch()
    test_op_registration()
    test_torch_compile()
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
