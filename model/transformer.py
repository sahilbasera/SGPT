"""SGPT decoder-only language model for document-packed sequences."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SGPTConfig:
    """Store the vocabulary size, context length, and Transformer dimensions."""

    vocab_size: int = 49_152
    max_seq_len: int = 2_048
    num_layers: int = 12
    model_dim: int = 768
    num_heads: int = 12
    mlp_dim: int = 2_048
    rope_base: float = 10_000.0
    norm_eps: float = 1e-5

    def __post_init__(self):
        """Check that the model dimensions work with attention and RoPE."""
        if min(self.vocab_size, self.max_seq_len, self.num_layers,
               self.model_dim, self.num_heads, self.mlp_dim) < 1:
            raise ValueError("Model dimensions and layer count must be positive.")
        if self.model_dim % self.num_heads or self.head_dim % 2:
            raise ValueError("Heads must divide model_dim and have even width for RoPE.")
        if self.rope_base <= 1 or self.norm_eps <= 0:
            raise ValueError("RoPE base must exceed one and norm_eps must be positive.")

    @property
    def head_dim(self):
        """Return the number of features in one attention head."""
        return self.model_dim // self.num_heads


class RMSNorm(nn.Module):
    """Normalize each token's feature vector by its root mean square."""

    def __init__(self, width, eps):
        """Create a learned scale per feature and store the stability constant."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        """Compute the normalization in FP32 and return the input dtype."""
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


def rotate_pairs(x, cos, sin):
    """Apply one rotation per adjacent coordinate pair of a head."""
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class SelfAttention(nn.Module):
    """Mix token representations using causal attention within each document."""

    def __init__(self, config):
        """Create the attention projections and precompute the RoPE rotations."""
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.qkv = nn.Linear(config.model_dim, 3 * config.model_dim, bias=False)
        self.out = nn.Linear(config.model_dim, config.model_dim, bias=False)
        frequencies = config.rope_base ** (-torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        angles = torch.outer(torch.arange(config.max_seq_len).float(), frequencies)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, doc_ids):
        """Project Q, K, and V, rotate Q and K, then apply the document mask."""
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = self.cos[:length].to(q.dtype), self.sin[:length].to(q.dtype)
        q, k = rotate_pairs(q, cos, sin), rotate_pairs(k, cos, sin)

        # Match document IDs and allow each query to see only itself and earlier keys.
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
        allowed = (same_doc & (doc_ids >= 0).unsqueeze(-1)).tril()
        # Give each pad query a safe softmax row. Its output is discarded by the layer.
        allowed.diagonal(dim1=-2, dim2=-1).fill_(True)
        heads = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed.unsqueeze(1))
        return self.out(heads.transpose(1, 2).reshape(batch, length, width))


class SwiGLU(nn.Module):
    """Apply a gated feed-forward network independently to each token."""

    def __init__(self, config):
        """Create the value and gate projections and the return to model width."""
        super().__init__()
        self.value = nn.Linear(config.model_dim, config.mlp_dim, bias=False)
        self.gate = nn.Linear(config.model_dim, config.mlp_dim, bias=False)
        self.down = nn.Linear(config.mlp_dim, config.model_dim, bias=False)

    def forward(self, x):
        """Multiply the value by the activated gate and project the result down."""
        return self.down(self.value(x) * F.silu(self.gate(x)))


class TransformerLayer(nn.Module):
    """Combine attention and a feed-forward network with residual connections."""

    def __init__(self, config: SGPTConfig):
        """Create separate normalization layers for attention and the MLP."""
        super().__init__()
        self.config = config
        self.attention_norm = RMSNorm(config.model_dim, config.norm_eps)
        self.attention = SelfAttention(config)
        self.mlp_norm = RMSNorm(config.model_dim, config.norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x: Tensor, doc_ids: Tensor) -> Tensor:
        """Update [batch, positions, model_dim] states and zero padded positions."""
        if x.ndim != 3 or x.shape[-1] != self.config.model_dim or doc_ids.shape != x.shape[:2]:
            raise ValueError("Expected matching batched hidden states and document IDs.")
        if not 1 <= x.shape[1] <= self.config.max_seq_len:
            raise ValueError("Sequence length outside configured range.")
        x = x + self.attention(self.attention_norm(x), doc_ids)
        x = x + self.mlp(self.mlp_norm(x))
        return x.masked_fill((doc_ids < 0).unsqueeze(-1), 0)


class SGPT(nn.Module):
    """Predict the next token with a decoder-only Transformer and tied embeddings."""

    def __init__(self, config: SGPTConfig):
        """Initialize the token embeddings, Transformer layers, and final norm."""
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.model_dim)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        self.layers = nn.ModuleList(TransformerLayer(config) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config.model_dim, config.norm_eps)

    def forward(self, input_ids: Tensor, doc_ids: Tensor, labels: Tensor = None):
        """Return vocabulary logits and optional mean loss for pre-shifted packed labels."""
        x = self.token_embedding(input_ids)
        for layer in self.layers:
            x = layer(x, doc_ids)
        # The LM head scores each vocabulary row using the actual embedding parameter.
        logits = F.linear(self.final_norm(x), self.token_embedding.weight)
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("Each input position needs one packed label.")
            targets = labels.reshape(-1).long()
            total = F.cross_entropy(logits.flatten(0, 1).float(), targets,
                                    ignore_index=-100, reduction="sum")
            # Average only scored positions and avoid division by zero on an all-masked batch.
            loss = total / (targets != -100).sum().clamp_min(1)
        return logits, loss
