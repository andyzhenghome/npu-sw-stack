"""
vLLM CoralNPU ModelRunner 适配

将 vLLM 的 ModelRunner 替换为 CoralNPU 后端,
管理 prefill/decode 阶段的前向传播。
"""

import torch
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("CoralNPUModelRunner")


class CoralNPUModelRunner:
    """
    CoralNPU vLLM ModelRunner。

    vLLM 推理流程:
    ┌──────────────────────────────────────────────────────────────────┐
    │  Prefill 阶段 (处理 prompt)                                     │
    │  ┌──────────────────────────────────────────────────────────┐  │
    │  │ input_ids = [1, 2, 3, 4, 5, ...]  (prompt tokens)       │  │
    │  │ → Embedding → Transformer Layers → LM Head             │  │
    │  │ → logits → argmax → first_token                          │  │
    │  └──────────────────────────────────────────────────────────┘  │
    │                          │                                     │
    │                          ▼                                     │
    │  Decode 阶段 (逐 token 生成)                                  │
    │  ┌──────────────────────────────────────────────────────────┐  │
    │  │ input_ids = [last_token]  (single token)                 │  │
    │  │ → Embedding → Transformer Layers → LM Head              │  │
    │  │ → logits → argmax → next_token                           │  │
    │  └──────────────────────────────────────────────────────────┘  │
    └──────────────────────────────────────────────────────────────────┘

    Continuous Batching:
    ┌──────────────────────────────────────────────────────────────────┐
    │  Step 0: [seq0: tokens 1-5]  [seq1: tokens 1-3]               │
    │  Step 1: [seq0: token 6]     [seq1: token 4]                   │
    │  Step 2: [seq0: token 7]     [seq1: DONE]     [seq2: tokens 1]│
    │  Step 3: [seq0: token 8]     [seq2: token 2]                   │
    └──────────────────────────────────────────────────────────────────┘
    """

    def __init__(self, worker, model_config, cache_config, **kwargs):
        self.worker = worker
        self.model_config = model_config
        self.cache_config = cache_config

        # 模型
        self.model = worker.model
        self.model_dtype = model_config.dtype

        # PagedAttention metadata
        self.attn_metadata = None

        logger.info("CoralNPUModelRunner initialized")

    def execute_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[Dict] = None,
        kv_caches: Optional[List] = None,
    ) -> Dict[str, Any]:
        """
        执行模型前向传播。

        Args:
            input_ids: [num_tokens] token IDs
            positions: [num_tokens] position IDs
            intermediate_tensors: prefill→decode 中间结果
            kv_caches: KV cache 列表 (PagedAttention)

        Returns:
            dict with hidden_states and attn_metadata
        """
        logger.info(
            f"execute_model: input_ids={input_ids.shape}, "
            f"positions={positions.shape}"
        )

        # 构建输入
        model_input = {
            "input_ids": input_ids,
            "positions": positions,
            "kv_caches": kv_caches,
        }

        if intermediate_tensors is not None:
            model_input["intermediate_tensors"] = intermediate_tensors

        # 前向传播
        with torch.no_grad():
            hidden_states = self.model(**model_input)

        return {
            "last_hidden_states": hidden_states,
            "attn_metadata": self.attn_metadata,
        }

    def _prepare_prefill(self, input_ids: torch.Tensor) -> Dict:
        """准备 prefill 阶段输入"""
        num_tokens = input_ids.shape[0]
        positions = torch.arange(0, num_tokens, device=input_ids.device)
        return {
            "input_ids": input_ids,
            "positions": positions,
        }

    def _prepare_decode(self, input_ids: torch.Tensor,
                          num_prefills: int) -> Dict:
        """准备 decode 阶段输入"""
        positions = torch.full(
            (input_ids.shape[0],),
            num_prefills,
            device=input_ids.device,
            dtype=torch.int32,
        )
        return {
            "input_ids": input_ids,
            "positions": positions,
        }

    def dummy_run(self, num_tokens: int = 1):
        """Warmup / dummy forward"""
        input_ids = torch.zeros(num_tokens, dtype=torch.int32)
        positions = torch.zeros(num_tokens, dtype=torch.int32)
        return self.execute_model(input_ids, positions)
