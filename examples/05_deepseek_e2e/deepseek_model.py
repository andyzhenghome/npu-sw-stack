"""
DeepSeek 模型定义 (简化版)

本模块实现 DeepSeek 架构的 PyTorch 模型，所有算子通过 torch.library
dispatch 到 CoralNPU 后端。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import logging

logger = logging.getLogger("DeepSeekModel")

try:
    import torch.library
    if not hasattr(torch.ops, "coralnpu"):
        torch.library.define("coralnpu::matmul", "Tensor(Tensor, Tensor) -> Tensor")
        torch.library.define("coralnpu::rms_norm", "Tensor(Tensor, Tensor, float) -> Tensor")
        torch.library.define("coralnpu::flash_attn", "Tensor(Tensor, Tensor, Tensor, float) -> Tensor")
        torch.library.impl("coralnpu::matmul", "CPU", lambda a, b: torch.matmul(a, b))
        torch.library.impl("coralnpu::rms_norm", "CPU",
                           lambda x, w, eps: F.rms_norm(x, (x.shape[-1],), w, eps))
        torch.library.impl("coralnpu::flash_attn", "CPU",
                           lambda q, k, v, scale: F.scaled_dot_product_attention(q, k, v))
except (ImportError, AttributeError):
    pass


class CoralNPU_RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        return torch.ops.coralnpu.rms_norm(x, self.weight, self.eps)


class CoralNPU_Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        return torch.ops.coralnpu.matmul(x, self.weight.t())


class DeepSeekAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = CoralNPU_Linear(self.hidden_size, 3 * self.hidden_size)
        self.o_proj = CoralNPU_Linear(self.hidden_size, self.hidden_size)

    def forward(self, x):
        B, N, H = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.hidden_size, dim=-1)
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.ops.coralnpu.flash_attn(q, k, v, self.scale)
        attn = attn.transpose(1, 2).contiguous().view(B, N, H)
        return self.o_proj(attn)


class DeepSeekMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = CoralNPU_Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = CoralNPU_Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = CoralNPU_Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        activated = F.silu(gate) * up
        return self.down_proj(activated)


class DeepSeekDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = DeepSeekAttention(config)
        self.mlp = DeepSeekMLP(config)
        self.input_layernorm = CoralNPU_RMSNorm(config.hidden_size)
        self.post_attention_layernorm = CoralNPU_RMSNorm(config.hidden_size)
        self.layer_idx = layer_idx

    def forward(self, x):
        normed = self.input_layernorm(x)
        attn_out = self.self_attn(normed)
        x = x + attn_out
        normed = self.post_attention_layernorm(x)
        mlp_out = self.mlp(normed)
        x = x + mlp_out
        return x


class DeepSeekModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            DeepSeekDecoderLayer(config, i)
            for i in range(config.num_hidden_layers)
        ])
        self.norm = CoralNPU_RMSNorm(config.hidden_size)
        self.lm_head = CoralNPU_Linear(config.hidden_size, config.vocab_size)

    def forward(self, input_ids, positions=None):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.lm_head(x)


class DeepSeekConfig:
    def __init__(
        self,
        vocab_size=102400,
        hidden_size=4096,
        intermediate_size=11008,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        dtype="float16",
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.dtype = dtype


def deepseek_tiny():
    config = DeepSeekConfig(
        vocab_size=32000, hidden_size=256, intermediate_size=512,
        num_hidden_layers=4, num_attention_heads=4,
        max_position_embeddings=512,
    )
    return DeepSeekModel(config)


def deepseek_small():
    config = DeepSeekConfig(
        vocab_size=32000, hidden_size=1024, intermediate_size=2048,
        num_hidden_layers=8, num_attention_heads=8,
        max_position_embeddings=1024,
    )
    return DeepSeekModel(config)
