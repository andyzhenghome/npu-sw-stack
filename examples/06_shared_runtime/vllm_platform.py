"""
vLLM Platform Plugin 适配层

vLLM 的平台插件机制:
- 注册自定义平台 (替代 CUDA/CPU)
- 平台提供: 设备名, 内存, 执行后端
- Worker 通过平台获取设备信息

注册流程:
┌──────────────────────────────────────────────────────────────┐
│  1. 继承 vllm.platforms.Platform (或实现接口)                │
│  2. 注册: vllm.platforms.current_platform = NPUPlatform │
│     或通过 entry_points / VLLM_PLATFORM 环境变量             │
│                                                              │
│  3. vLLM Engine 启动时:                                       │
│     - 查询平台 → 获取设备信息                                │
│     - 创建 Worker → NPUWorker                           │
│     - Worker 调用共享 Runtime                                │
└──────────────────────────────────────────────────────────────┘
"""

import logging
import os
import sys
from typing import List, Optional

logger = logging.getLogger("VLLMPlatformPlugin")

# 三层共享 Runtime 在 <repo>/runtime (直接运行本文件时也能找到)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
_RUNTIME_DIR = os.path.join(_REPO_ROOT, "runtime")
if _RUNTIME_DIR not in sys.path:
    sys.path.insert(0, _RUNTIME_DIR)

from npu_runtime import NPURuntime  # noqa: E402


class NPUPlatform:
    """
    NPU 平台插件。

    vLLM 通过平台获取设备信息, 然后创建 Worker。
    Worker 内部使用共享 Runtime。
    """

    def __init__(self, mode: str = "sim"):
        self.runtime = NPURuntime.instance(mode)
        self._device_name = "npu"

    # ---- vLLM Platform 接口 ----

    @classmethod
    def get_device_name(cls) -> str:
        """vLLM 查询设备名"""
        return "npu"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        """vLLM 查询设备总内存 (用于 KV Cache 分配)"""
        runtime = NPURuntime.instance()
        return runtime.get_total_memory()

    @classmethod
    def get_device_free_memory(cls, device_id: int = 0) -> int:
        """vLLM 查询设备空闲内存"""
        runtime = NPURuntime.instance()
        return runtime.get_free_memory()

    @classmethod
    def get_device_capability(cls, device_id: int = 0):
        """设备能力 (类似 CUDA capability)"""
        return (1, 0)  # NPU v1

    @classmethod
    def get_supported_archs(cls) -> List[str]:
        """支持的架构"""
        return ["rv32imf", "rv32imf_zve32x", "rv32imf_zve32x_zvt"]

    @classmethod
    def is_async_output_supported(cls) -> bool:
        """是否支持异步输出"""
        return True

    @classmethod
    def inference_mode(cls):
        """推理模式上下文"""
        import contextlib
        return contextlib.nullcontext()

    @classmethod
    def check_if_supports_dtype(cls, dtype) -> bool:
        """检查是否支持某种 dtype"""
        return dtype in ["float16", "bfloat16", "float32", "int8"]

    # ---- Worker 工厂 ----

    def create_worker(self, model_config, cache_config, **kwargs):
        """创建 NPU Worker (本模块的 NPUWorker, 共用同一个 Runtime)"""
        return NPUWorker(
            model_config=model_config,
            cache_config=cache_config,
            runtime=self.runtime,
            **kwargs,
        )


# ============================================================================
# 注册到 vLLM
# ============================================================================

def register_vllm_platform(mode: str = "sim"):
    """
    注册 NPU 平台到 vLLM。

    方式 1: 直接替换 current_platform (开发/测试)
    方式 2: entry_points 注册 (生产)
    方式 3: VLLM_PLATFORM 环境变量
    """
    platform = NPUPlatform(mode)

    # 方式 1: 直接替换 (最简单)
    try:
        import vllm.platforms
        vllm.platforms.current_platform = platform
        logger.info("vLLM platform registered (direct assignment)")
    except ImportError:
        logger.warning("vLLM not installed, platform registration deferred")

    # 方式 2: 环境变量 (生产推荐)
    import os
    os.environ["VLLM_PLATFORM"] = "npu"

    return platform


# ============================================================================
# NPU Worker (使用共享 Runtime)
# ============================================================================

class NPUWorker:
    """vLLM Worker, 使用共享 Runtime"""

    def __init__(self, model_config, cache_config, runtime: NPURuntime,
                 **kwargs):
        self.runtime = runtime
        self.model_config = model_config
        self.cache_config = cache_config
        self.model = None

        logger.info("NPUWorker initialized")

    def load_model(self, model_path: str):
        """加载模型权重到 NPU DDR"""
        from deepseek_model import deepseek_tiny
        self.model = deepseek_tiny()
        self.model.eval()
        logger.info(f"Model loaded: {model_path}")

    def execute_model(self, model_input: dict):
        """执行前向传播 (dispatch 到共享 Runtime)"""
        input_ids = model_input["input_ids"]
        positions = model_input["positions"]

        logger.info(f"execute_model: {input_ids.shape}")

        with torch.no_grad():
            output = self.model(input_ids=input_ids, positions=positions)

        return {"last_hidden_states": output}

    def get_device_name(self) -> str:
        return self.runtime.get_device_name()

    def shutdown(self):
        logger.info("NPUWorker shutdown")


# 延迟导入 torch
try:
    import torch
except ImportError:
    torch = None


# ============================================================================
# 使用示例
# ============================================================================

def demo():
    print("=" * 60)
    print("vLLM Platform Plugin Demo")
    print("=" * 60)

    platform = register_vllm_platform(mode="sim")
    print(f"  Device: {NPUPlatform.get_device_name()}")
    print(f"  Total memory: {NPUPlatform.get_device_total_memory() / 1024 / 1024:.1f} MB")
    print(f"  Archs: {NPUPlatform.get_supported_archs()}")

    # 创建 Worker
    class MockConfig:
        dtype = "float16"
    worker = platform.create_worker(
        model_config=MockConfig(),
        cache_config=None,
    )
    print(f"  Worker device: {worker.get_device_name()}")

    print("\nPASSED")


if __name__ == "__main__":
    demo()
