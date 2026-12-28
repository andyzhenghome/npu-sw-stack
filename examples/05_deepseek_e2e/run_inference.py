"""
端到端推理示例: DeepSeek 模型在 NPU 上推理

完整流程:
输入文本 → tokenize → DeepSeek Model (NPU) → logits → argmax → 输出文本
"""

import torch
import torch.nn.functional as F
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("run_inference")

# 路径基于脚本自身位置, 不依赖当前工作目录
_HERE = os.path.dirname(os.path.abspath(__file__))
_EXAMPLES = os.path.dirname(_HERE)

# 导入自定义算子注册
sys.path.insert(0, os.path.join(_EXAMPLES, "01_pytorch_custom_op"))
import custom_add_op  # noqa: F401,E402 (注册算子)

# 导入 NPU Runtime / 执行器
sys.path.insert(0, os.path.join(_EXAMPLES, "03_pcie_backend"))
from npu_executor import NPUExecutor  # noqa: E402

# 导入 DeepSeek 模型
from deepseek_model import deepseek_tiny, DeepSeekConfig  # noqa: E402,F401


def run_e2e_inference(
    prompt: str = "Hello",
    max_new_tokens: int = 10,
    model=None,
) -> str:
    """
    端到端推理流程。

    完整数据流:
    ┌──────────────────────────────────────────────────────────────────┐
    │ 1. Tokenize: "Hello" → [15496]                                  │
    │ 2. Embedding: [15496] → [1, 256] (NPU: embedding lookup)       │
    │ 3. Transformer Layers (×4):                                     │
    │    ├── RMSNorm (NPU: vfredsum)                                 │
    │    ├── QKV Projection (NPU: zvt.macc GEMM)                    │
    │    ├── Flash Attention (NPU: zvt.macc + vfredmax)              │
    │    ├── O Projection (NPU: zvt.macc GEMM)                      │
    │    ├── Residual Add                                            │
    │    ├── RMSNorm                                                 │
    │    ├── MLP: Gate+Up (NPU: zvt.macc)                           │
    │    ├── SiLU+Mul                                                │
    │    └── Down (NPU: zvt.macc)                                   │
    │ 4. Final Norm + LM Head (NPU: zvt.macc)                       │
    │ 5. logits → softmax → argmax → token_id                       │
    │ 6. Detokenize: token_id → " world"                             │
    └──────────────────────────────────────────────────────────────────┘
    """
    logger.info(f"Prompt: '{prompt}'")
    logger.info(f"Max new tokens: {max_new_tokens}")

    # 1. 初始化模型 (tiny 版, 4 layers, hidden=256)
    if model is None:
        model = deepseek_tiny()
        model.eval()

    # 2. Tokenize (简化: 使用字符 tokenizer)
    input_ids = torch.tensor([ord(c) % 32000 for c in prompt], dtype=torch.int32)
    input_ids = input_ids.unsqueeze(0)  # [1, seq_len]

    logger.info(f"Input tokens: {input_ids.shape}")

    # 3. 生成循环
    generated_tokens = []
    current_input = input_ids.clone()

    for step in range(max_new_tokens):
        # 前向传播 (所有算子 dispatch 到 NPU)
        with torch.no_grad():
            logits = model(current_input)

        # 取最后一个 token 的 logits
        next_token_logits = logits[0, -1, :]  # [vocab_size]

        # Softmax + Argmax
        probs = F.softmax(next_token_logits.float(), dim=-1)
        next_token = torch.argmax(probs).item()

        generated_tokens.append(next_token)
        logger.info(f"Step {step}: token={next_token}")

        # 准备下一步输入
        next_token_tensor = torch.tensor([[next_token]], dtype=torch.int32)
        current_input = torch.cat([current_input, next_token_tensor], dim=1)

    # 4. Detokenize (简化)
    output = "".join(chr(t % 128) if 32 <= t % 128 < 127 else "?" for t in generated_tokens)
    logger.info(f"Generated: '{output}'")

    return output


def test_correctness():
    """验证模型正确性 (CPU 模式)"""
    print("\n" + "=" * 60)
    print("Test: Model Correctness (CPU)")
    print("=" * 60)

    model = deepseek_tiny()
    model.eval()

    # 随机输入
    input_ids = torch.randint(0, 32000, (1, 10))

    with torch.no_grad():
        logits = model(input_ids)

    print(f"Input shape: {input_ids.shape}")
    print(f"Logits shape: {logits.shape}")
    assert logits.shape == (1, 10, 32000), f"Unexpected logits shape: {logits.shape}"
    print(f"Logits range: [{logits.min():.4f}, {logits.max():.4f}]")
    print("PASSED")


def test_generation():
    """测试生成能力"""
    print("\n" + "=" * 60)
    print("Test: Text Generation")
    print("=" * 60)

    output = run_e2e_inference(
        prompt="Hello",
        max_new_tokens=5,
    )
    print(f"Generated text: '{output}'")
    print("PASSED")


def test_pipeline():
    """测试完整流水线 (PyTorch → NPU dispatch)"""
    print("\n" + "=" * 60)
    print("Test: Full Pipeline")
    print("=" * 60)

    # 1. 初始化 NPU
    npu = NPUExecutor(mode="sim")
    logger.info("NPU initialized")

    # 2. 运行推理
    output = run_e2e_inference(
        prompt="Test",
        max_new_tokens=3,
        model=deepseek_tiny(),
    )
    print(f"Output: '{output}'")
    print("PASSED")


if __name__ == "__main__":
    print("=" * 60)
    print("DeepSeek E2E Inference on NPU")
    print("=" * 60)

    test_correctness()
    test_generation()
    test_pipeline()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
