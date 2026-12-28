"""
DeepSeek 模型定义 (简化版)

本模块实现 DeepSeek 架构的 PyTorch 模型，所有算子通过 torch.library
dispatch 到 NPU 后端。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import logging

logger = logging.getLogger("DeepSeekModel")

_NPU_SCHEMAS = {
    "matmul": "(Tensor a, Tensor b) -> Tensor",
    "rms_norm": "(Tensor x, Tensor w, float eps) -> Tensor",
    "flash_attn": "(Tensor q, Tensor k, Tensor v, float scale) -> Tensor",
}


def _rms_norm_cpu(x, w, eps: float):
    """CPU fallback: RMSNorm"""
    variance = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    return (x * torch.rsqrt(variance + eps) * w).to(x.dtype)


def _flash_attn_cpu(q, k, v, scale: float):
    """CPU fallback: Flash Attention (显式使用 scale)"""
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = torch.softmax(attn, dim=-1)
    return torch.matmul(attn, v)


def _register_npu_ops():
    """注册 npu:: 算子 (已注册的跳过, 例如被 custom_add_op 先注册过)"""
    try:
        import torch.library
    except ImportError:
        return
    registered = {
        n.split("::", 1)[1]
        for n in torch._C._dispatch_get_all_op_names()
        if n.startswith("npu::")
    }
    for name, schema in _NPU_SCHEMAS.items():
        if name not in registered:
            torch.library.define(f"npu::{name}", schema)
    fallbacks = {
        "matmul": torch.matmul,
        "rms_norm": _rms_norm_cpu,
        "flash_attn": _flash_attn_cpu,
    }
    for name, fn in fallbacks.items():
        qualname = f"npu::{name}"
        # 已经有 CPU kernel 就不重复注册 (避免 override 警告)
        if torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "CPU"):
            continue
        torch.library.impl(qualname, "CPU", fn)


_register_npu_ops()


class NPU_RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        return torch.ops.npu.rms_norm(x, self.weight, self.eps)


class NPU_Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        return torch.ops.npu.matmul(x, self.weight.t())


class DeepSeekAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = NPU_Linear(self.hidden_size, 3 * self.hidden_size)
        self.o_proj = NPU_Linear(self.hidden_size, self.hidden_size)

    def forward(self, x):
        B, N, H = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.hidden_size, dim=-1)
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.ops.npu.flash_attn(q, k, v, self.scale)
        attn = attn.transpose(1, 2).contiguous().view(B, N, H)
        return self.o_proj(attn)


class DeepSeekMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = NPU_Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = NPU_Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = NPU_Linear(config.intermediate_size, config.hidden_size)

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
        self.input_layernorm = NPU_RMSNorm(config.hidden_size)
        self.post_attention_layernorm = NPU_RMSNorm(config.hidden_size)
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
        self.norm = NPU_RMSNorm(config.hidden_size)
        self.lm_head = NPU_Linear(config.hidden_size, config.vocab_size)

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
