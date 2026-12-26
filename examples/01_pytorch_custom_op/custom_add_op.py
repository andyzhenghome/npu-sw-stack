"""
PyTorch 自定义算子示例: torch.library 注册 + 自定义后端 dispatch

本示例演示如何为 CoralNPU 注册自定义算子，包括:
1. torch.library.define - 定义算子签名
2. torch.library.impl - CPU fallback (调试用)
3. torch.library.impl - NPU 后端 dispatch
4. torch.compile - 图编译与 dispatch 验证
"""

import torch
import torch.library
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# Step 1: 定义自定义算子
# ============================================================================

# 定义 matmul 算子签名
# 格式: "namespace::op_name", "返回类型(参数类型)"
torch.library.define(
    "coralnpu::matmul",
    "Tensor(Tensor, Tensor) -> Tensor"
)

# 定义 rms_norm 算子签名
torch.library.define(
    "coralnpu::rms_norm",
    "Tensor(Tensor, Tensor, float) -> Tensor"
)

# 定义 flash_attention 算子签名
torch.library.define(
    "coralnpu::flash_attn",
    "Tensor(Tensor, Tensor, Tensor, float) -> Tensor"
)


# ============================================================================
# Step 2: CPU Fallback 实现 (用于调试和验证)
# ============================================================================

def coralnpu_matmul_cpu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """CPU fallback: 用于验证算子逻辑正确性"""
    logger.debug(f"CPU matmul: a.shape={a.shape}, b.shape={b.shape}")
    return torch.matmul(a, b)


def coralnpu_rms_norm_cpu(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """CPU fallback: RMS Normalization"""
    variance = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return (x * weight).to(x.dtype)


def coralnpu_flash_attn_cpu(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    """CPU fallback: Flash Attention"""
    attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn_weights = torch.softmax(attn_weights, dim=-1)
    return torch.matmul(attn_weights, v)


# 注册 CPU fallback
torch.library.impl("coralnpu::matmul", "CPU", coralnpu_matmul_cpu)
torch.library.impl("coralnpu::rms_norm", "CPU", coralnpu_rms_norm_cpu)
torch.library.impl("coralnpu::flash_attn", "CPU", coralnpu_flash_attn_cpu)


# ============================================================================
# Step 3: CoralNPU 后端实现 (dispatch 到 NPU)
# ============================================================================

class CoralNPUDispatcher:
    """
    CoralNPU 算子调度器。

    负责将 PyTorch 算子 dispatch 到 CoralNPU Runtime。
    在仿真模式下，使用 CoralNPU 仿真器；在硬件模式下，使用 PCIe Runtime。
    """

    def __init__(self, mode="sim"):
        """
        Args:
            mode: "sim" 使用仿真器, "hw" 使用真实 PCIe 硬件
        """
        self.mode = mode
        self._runtime = None

    @property
    def runtime(self):
        if self._runtime is None:
            if self.mode == "sim":
                from coralnpu_sim_runtime import CoralNPUSimRuntime
                self._runtime = CoralNPUSimRuntime()
            else:
                from npu_pcie_runtime import CoralNPUHWRuntime
                self._runtime = CoralNPUHWRuntime()
        return self._runtime

    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Dispatch matmul 到 NPU"""
        logger.info(f"Dispatching matmul to CoralNPU ({self.mode})")
        # 1. 将 tensor 数据拷贝到 NPU 内存
        npu_a = self.runtime.copy_to_npu(a)
        npu_b = self.runtime.copy_to_npu(b)
        # 2. 在 NPU 上执行
        npu_c = self.runtime.execute_matmul(npu_a, npu_b)
        # 3. 将结果拷贝回 Host
        return self.runtime.copy_from_npu(npu_c)

    def rms_norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        logger.info(f"Dispatching rms_norm to CoralNPU ({self.mode})")
        npu_x = self.runtime.copy_to_npu(x)
        npu_weight = self.runtime.copy_to_npu(weight)
        npu_out = self.runtime.execute_rms_norm(npu_x, npu_weight, eps)
        return self.runtime.copy_from_npu(npu_out)

    def flash_attn(self, q, k, v, scale):
        logger.info(f"Dispatching flash_attn to CoralNPU ({self.mode})")
        npu_q = self.runtime.copy_to_npu(q)
        npu_k = self.runtime.copy_to_npu(k)
        npu_v = self.runtime.copy_to_npu(v)
        npu_out = self.runtime.execute_flash_attn(npu_q, npu_k, npu_v, scale)
        return self.runtime.copy_from_npu(npu_out)


# 全局 dispatcher 实例
_dispatcher = None


def _get_dispatcher():
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = CoralNPUDispatcher(mode="sim")
    return _dispatcher


def coralnpu_matmul_npu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """NPU 实现: matmul"""
    return _get_dispatcher().matmul(a, b)


def coralnpu_rms_norm_npu(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """NPU 实现: rms_norm"""
    return _get_dispatcher().rms_norm(x, weight, eps)


def coralnpu_flash_attn_npu(q, k, v, scale):
    """NPU 实现: flash_attn"""
    return _get_dispatcher().flash_attn(q, k, v, scale)


# 注册 NPU 后端
torch.library.impl("coralnpu::matmul", "coralnpu", coralnpu_matmul_npu)
torch.library.impl("coralnpu::rms_norm", "coralnpu", coralnpu_rms_norm_npu)
torch.library.impl("coralnpu::flash_attn", "coralnpu", coralnpu_flash_attn_npu)


# ============================================================================
# Step 4: 自定义 PyTorch 后端 (torch.compile backend)
# ============================================================================

def coralnpu_backend_fn(model: torch.fx.GraphModule, example_inputs):
    """
    torch.compile 的自定义后端函数。

    将 FX 图中的每个算子替换为我们注册的自定义算子。
    """
    logger.info(f"Compiling graph with {len(model.graph.nodes)} nodes")

    for node in model.graph.nodes:
        if node.op == "call_function":
            # 将 torch.matmul 替换为 coralnpu::matmul
            if node.target == torch.matmul:
                with model.graph.inserting_after(node):
                    new_node = model.graph.create_node(
                        "call_function",
                        target=torch.ops.coralnpu.matmul.default,
                        args=node.args,
                    )
                node.replace_all_uses_with(new_node)
                model.graph.erase_node(node)
                logger.debug(f"Replaced torch.matmul → coralnpu::matmul")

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
    cpu_result = coralnpu_matmul_cpu(a, b)

    # NPU 结果 (仿真)
    npu_result = coralnpu_matmul_npu(a, b)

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
    compiled_model = torch.compile(model, backend=coralnpu_backend_fn)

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

    # 列出已注册的 coralnpu 算子
    ops = torch.library.list_names("coralnpu")
    print(f"Registered coralnpu ops: {ops}")

    for op_name in ops:
        op = getattr(torch.ops.coralnpu, op_name)
        print(f"  {op_name}: {op}")

    print("PASSED ✓")


if __name__ == "__main__":
    test_basic_dispatch()
    test_op_registration()
    test_torch_compile()
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
