"""
vLLM CoralNPU Worker 适配

将 vLLM 的 Worker 层替换为 CoralNPU 后端。
"""

import torch
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("CoralNPUWorker")


class CoralNPUWorker:
    """
    CoralNPU vLLM Worker。

    vLLM 架构:
    ┌──────────┐    ┌────────────┐    ┌──────────────┐    ┌──────────┐
    │ Engine   │ →  │ Scheduler │ →  │ ModelRunner │ →  │ Worker   │
    │ (HTTP)   │    │ (Batch)   │    │ (Forward)   │    │ (Exec)   │
    └──────────┘    └────────────┘    └──────────────┘    └──────────┘
                                                              │
                                                    ┌─────────┴─────────┐
                                                    │ CoralNPU Worker   │
                                                    │ (本类)            │
                                                    └───────────────────┘

    职责:
    1. 管理 NPU 设备资源
    2. 加载模型权重到 NPU
    3. 执行模型前向传播
    4. 管理 KV Cache
    """

    def __init__(self, model_config, device_config, cache_config, **kwargs):
        self.model_config = model_config
        self.device_config = device_config
        self.cache_config = cache_config

        # 初始化 NPU
        from npu_executor import NPUExecutor
        self.npu = NPUExecutor(mode="sim")

        # 模型
        self.model = None
        self.model_dtype = model_config.dtype

        logger.info("CoralNPUWorker initialized")

    def load_model(self, model_path: str):
        """
        加载模型权重到 NPU。

        流程:
        1. 加载 safetensors 权重
        2. 将权重 DMA 到 NPU DDR
        3. 构建 PyTorch 模型 (dispatch 到 NPU)
        """
        from deepseek_model import DeepSeekModel

        # 加载模型
        self.model = DeepSeekModel.from_pretrained(model_path)
        self.model = self.model.to("coralnpu")  # dispatch 到 NPU

        logger.info(f"Model loaded from {model_path}")

    def execute_model(self, model_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行模型前向传播。

        Args:
            model_input: 包含以下字段的字典:
                - input_ids: [num_tokens] token IDs
                - positions: [num_tokens] position IDs
                - intermediate_tensors: 中间结果 (prefill/decode 切换)
                - kv_caches: KV cache 列表

        Returns:
            dict with:
                - hidden_states: [num_tokens, hidden_size]
                - attn_metadata: attention metadata
        """
        input_ids = model_input["input_ids"]
        positions = model_input["positions"]

        logger.info(
            f"execute_model: input_ids={input_ids.shape}, "
            f"positions={positions.shape}"
        )

        # 前向传播 (所有算子 dispatch 到 NPU)
        with torch.no_grad():
            output = self.model(input_ids=input_ids, positions=positions)

        return {
            "hidden_states": output,
            "attn_metadata": None,
        }

    def execute_model_dummy(self, **kwargs):
        """Dummy forward (用于 warmup)"""
        return self.execute_model(kwargs)

    def get_device_name(self) -> str:
        return "coralnpu"

    def get_device_total_memory(self) -> int:
        """返回 NPU 可用内存 (bytes)"""
        return 64 * 1024 * 1024  # 64 MB DDR

    def get_supported_block_sizes(self) -> List[int]:
        """返回支持的 KV Cache 块大小"""
        return [16, 32, 64, 128]

    def initialize_cache(self, num_blocks: int, kv_cache_block_size: int):
        """
        初始化 KV Cache。

        KV Cache 存储在 NPU DTCM 或 DDR 中。
        """
        num_gpus = 1
        kv_cache_size = num_blocks * kv_cache_block_size * 2 * 128 * 2  # K+V, head_dim, fp16
        logger.info(
            f"KV Cache: {num_blocks} blocks × {kv_cache_block_size} "
            f"= {kv_cache_size} bytes"
        )

    def shutdown(self):
        """清理资源"""
        logger.info("CoralNPUWorker shutdown")
