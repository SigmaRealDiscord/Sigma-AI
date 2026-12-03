from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from .config import SigmaConfig
from .vision import VisionEncoder


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        scale = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config: SigmaConfig):
        super().__init__()
        self.heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = config.dropout

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.proj(attended)


class FeedForward(nn.Module):
    def __init__(self, config: SigmaConfig):
        super().__init__()
        self.up = nn.Linear(config.d_model, config.ffn_dim, bias=False)
        self.down = nn.Linear(config.ffn_dim, config.d_model, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class DecoderBlock(nn.Module):
    def __init__(self, config: SigmaConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class SigmaModel(nn.Module):
    """Decoder-only Transformer with an optional trainable visual patch encoder."""
    def __init__(self, config: SigmaConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.vision_encoder = VisionEncoder(
            config.d_model, config.image_size, config.vision_patch_size
        )
        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _image_prefix(self, image_pixels, batch_size, device):
        if image_pixels is None:
            return None
        if image_pixels.ndim == 4:
            image_pixels = image_pixels.unsqueeze(1)
        if image_pixels.ndim != 5:
            raise ValueError("Images must have shape [batch, images, 3, height, width]")
        if image_pixels.shape[0] != batch_size:
            raise ValueError("Image batch size must match text batch size")
        batch, image_count, channels, height, width = image_pixels.shape
        flat = image_pixels.reshape(batch * image_count, channels, height, width)
        patches = self.vision_encoder(flat)
        return patches.reshape(batch, image_count * patches.shape[1], self.config.d_model).to(device)

    def forward(self, input_ids, targets=None, image_pixels=None):
        batch, text_length = input_ids.shape
        image_prefix = self._image_prefix(image_pixels, batch, input_ids.device)
        text_embeddings = self.token_embedding(input_ids)
        if image_prefix is not None:
            x = torch.cat((image_prefix, text_embeddings), dim=1)
        else:
            x = text_embeddings
        length = x.shape[1]
        if length > self.config.max_seq_len:
            raise ValueError("Input plus image patches exceeds Sigma context window")
        positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
        x = x + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        logits = logits[:, -text_length:, :]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=256, temperature=0.8, top_k=40, image_pixels=None):
        self.eval()
        image_count = 0
        if image_pixels is not None:
            image_count = image_pixels.shape[1] if image_pixels.ndim == 5 else 1
        image_tokens = image_count * self.vision_encoder.patch_count
        text_context = self.config.max_seq_len - image_tokens
        if text_context < 2:
            raise ValueError("Image patches exceed the model context window")
        for _ in range(max_new_tokens):
            context = input_ids[:, -text_context:]
            logits, _ = self(context, image_pixels=image_pixels)
            next_logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < values[:, [-1]]] = -float("inf")
            probs = torch.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat((input_ids, next_id), dim=1)
            if int(next_id.item()) == 257:
                break
        return input_ids
