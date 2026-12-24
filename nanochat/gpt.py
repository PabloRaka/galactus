"""
GPT model (rewrite, a lot simpler)
Notable features:
- rotary embeddings (and no positional embeddings)
- QK norm
- untied weights for token embedding and lm_head
- relu^2 activation in MLP
- norm after token embedding
- no learnable params in rmsnorm
- no bias in linear layers
- Group-Query Attention (GQA) support for more efficient inference
- Flash Attention 3 integration
"""

from functools import partial
from dataclasses import dataclass

import fire
import fire.nn as nn
import fire.nn.functional as F

from nanochat.common import get_dist_info, print0, COMPUTE_DTYPE
from nanochat.optim import MuonAdamW

# Our custom Flash Attention module that automatically uses FA3 when compatible and SDPA fallback otherwise
from nanochat import flash_attention as _flash_attention
from nanochat.flash_attention import flash_attn

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6 # number of query heads
    n_kv_head: int = 6 # number of key/value heads (GQA)
    n_embd: int = 768
    # Sliding window attention pattern string, tiled across layers. Final layer always L.
    # Characters: L=long (full context), S=short (quarter context)
    # Examples: "L"=all full context, "SL"=alternating, "SSL"=two short then one long
    window_pattern: str = "SSSL"


def norm(x):
    return F.rms_norm(x, (x.size(-1),)) # note that this will run in bf16, seems ok

def _is_cuda_tensor(x):
    return str(x.device).startswith("cuda")

class Linear(nn.Linear):
    """nn.Linear that preserves FP32 master weights while running matmuls in activation dtype."""
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, fp32_out=False):
        super().__init__(in_features, out_features, bias=bias, device=device)
        self.in_features = in_features
        self.out_features = out_features
        self.fp32_out = bool(fp32_out)
        if dtype is not None:
            self.to(dtype=dtype)

    def forward(self, x):
        if hasattr(F, "linear_fp32_grad"):
            return F.linear_fp32_grad(
                x, self.weight, self.bias, fp32_out=bool(self.fp32_out and x.dtype == fire.float16)
            )
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
        b = None if self.bias is None else (self.bias if self.bias.dtype == x.dtype else self.bias.to(dtype=x.dtype))
        out = F.linear(x, w, b)
        return out.float() if (self.fp32_out and x.dtype == fire.float16) else out


def has_ve(layer_idx, n_layer):
    """Returns True if GPT layer should have Value Embedding (alternating, last layer always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2

def apply_rotary_emb(x, cos, sin):
    # note: this rotates by -theta, the transpose of the textbook convention. Functionally
    # equivalent (only the relative q/k rotation matters), kept for checkpoint compatibility.
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return fire.cat([y1, y2], 3)

class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx, device=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False, device=device)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False, device=device)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False, device=device)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False, device=device)
        self.ve_gate_channels = 12
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False, device=device) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        B, T, C = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D) - FA3's native layout, no transpose needed!
        if (
            hasattr(F, "qkv_linear_fp32_grad")
            and type(self.c_q) is Linear
            and type(self.c_k) is Linear
            and type(self.c_v) is Linear
            and self.c_q.bias is None
            and self.c_k.bias is None
            and self.c_v.bias is None
            and x.dtype in (fire.float16, fire.bfloat16)
            and _is_cuda_tensor(x)
        ):
            q, k, v = F.qkv_linear_fp32_grad(x, self.c_q.weight, self.c_k.weight, self.c_v.weight)
            q = q.view(B, T, self.n_head, self.head_dim)
            k = k.view(B, T, self.n_kv_head, self.head_dim)
            v = v.view(B, T, self.n_kv_head, self.head_dim)
        elif (
            hasattr(F, "fp8_qkv_linear")
            and type(self.c_q).__name__ == "Float8Linear"
            and type(self.c_k).__name__ == "Float8Linear"
            and type(self.c_v).__name__ == "Float8Linear"
            and self.c_q.bias is None
            and self.c_k.bias is None
            and self.c_v.bias is None
            and not getattr(self.c_q, "fp32_out", False)
            and not getattr(self.c_k, "fp32_out", False)
            and not getattr(self.c_v, "fp32_out", False)
        ):
            x_qkv = x if x.dtype == COMPUTE_DTYPE else x.to(COMPUTE_DTYPE)
            q, k, v = F.fp8_qkv_linear(x_qkv, self.c_q.weight, self.c_k.weight, self.c_v.weight)
            q = q.view(B, T, self.n_head, self.head_dim)
            k = k.view(B, T, self.n_kv_head, self.head_dim)
            v = v.view(B, T, self.n_kv_head, self.head_dim)
        else:
            q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
            k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
            v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate_logits = self.ve_gate(x[..., :self.ve_gate_channels])  # (B, T, n_kv_head)
            if hasattr(F, "sigmoid_gated_add"):
                v = F.sigmoid_gated_add(v, ve, gate_logits, scale=3.0)
            else:
                gate = 3 * fire.sigmoid(gate_logits)  # range (0, 3)
                v = v + gate.unsqueeze(-1) * ve

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding
        if len(cos_sin) == 3:
            cos, sin, rope_seqlens = cos_sin
        else:
            cos, sin = cos_sin
            rope_seqlens = None
        use_fa3 = _flash_attention.USE_FA3 or getattr(flash_attn, "USE_FA3", False)
        if kv_cache is not None and rope_seqlens is not None and not use_fa3 and hasattr(F, "qk_rope_rms_norm"):
            q, k = F.qk_rope_rms_norm(q, k, cos, sin, scale=1.2, conj=True, cache_seqlens=rope_seqlens)
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
            )
            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)
            y = y.contiguous().view(B, T, -1)
        elif kv_cache is None and not use_fa3 and hasattr(F, "qk_rope_rms_norm"):
            # Dual QK-RoPE-RMSNorm in contiguous (B, T, H, D) with zero-copy transposed views into SDPA
            q, k = F.qk_rope_rms_norm(q, k, cos, sin, scale=1.2, conj=True)
            y = flash_attn.flash_attn_bhtd(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                causal=True, window_size=window_size,
            )
            y = y.transpose(1, 2).contiguous().view(B, T, -1)
        elif kv_cache is None and hasattr(F, "rope_rms_norm") and not use_fa3:
            # Pre-RoPE (B, H, T, D) training fast path: fuse transpose into rope_rms_norm output
            cos_bhtd, sin_bhtd = cos.transpose(1, 2), sin.transpose(1, 2)
            q = F.rope_rms_norm(q.transpose(1, 2), cos_bhtd, sin_bhtd, scale=1.2, conj=True)
            k = F.rope_rms_norm(k.transpose(1, 2), cos_bhtd, sin_bhtd, scale=1.2, conj=True)
            v = v.transpose(1, 2)
            y = flash_attn.flash_attn_bhtd(q, k, v, causal=True, window_size=window_size)
            y = y.transpose(1, 2).contiguous().view(B, T, -1)
        else:
            if hasattr(F, "rope_rms_norm"):
                q = F.rope_rms_norm(q, cos, sin, scale=1.2, conj=True)
                k = F.rope_rms_norm(k, cos, sin, scale=1.2, conj=True)
            else:
                q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
                q, k = norm(q), norm(k) # QK norm
                q = q * 1.2  # sharper attention (split scale between Q and K), TODO think through better
                k = k * 1.2

            # Flash Attention (FA3 or SDPA fallback)
            # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
            if kv_cache is None:
                # Training: causal attention with optional sliding window
                y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
            else:
                # Inference: use flash_attn_with_kvcache which handles cache management
                k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
                y = flash_attn.flash_attn_with_kvcache(
                    q, k_cache, v_cache,
                    k=k, v=v,
                    cache_seqlens=kv_cache.cache_seqlens,
                    causal=True,
                    window_size=window_size,
                )
                # Advance position after last layer processes
                if self.layer_idx == kv_cache.n_layers - 1:
                    kv_cache.advance(T)

            # Re-assemble the heads
            y = y.contiguous().view(B, T, -1)

        # Project back to residual stream
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config, device=None):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False, device=device)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False, device=device, fp32_out=True)

    def forward(self, x, residual=None):
        x = self.c_fc(x)
        if x.dtype == fire.float16:
            x = F.scaled_relu2(x) if hasattr(F, "scaled_relu2") else (F.relu(x) * 0.5).square()
            proj = self.c_proj(x)
            if residual is not None and hasattr(F, "mlp_residual4"):
                return F.mlp_residual4(residual, proj)
            out = proj.float() * 4.0
            return residual + out if residual is not None else out
        x = F.relu2(x) if hasattr(F, "relu2") else F.relu(x).square()
        x = self.c_proj(x)
        return residual + x if residual is not None else x


class Block(nn.Module):
    def __init__(self, config, layer_idx, device=None):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx, device=device)
        self.mlp = MLP(config, device=device)

    def forward(self, x, ve, cos_sin, window_size, kv_cache, skip=None):
        if COMPUTE_DTYPE in (fire.float16, fire.bfloat16):
            if skip is not None and hasattr(F, "mix_rms_norm"):
                x, attn_in = F.mix_rms_norm(x, skip[0], skip[1], skip[2], eps=1e-6, out_dtype=COMPUTE_DTYPE)
            else:
                if skip is not None:
                    x = skip[1] * x + skip[2] * skip[0]
                attn_in = norm(x).to(COMPUTE_DTYPE)
            attn_out = self.attn(attn_in, ve, cos_sin, window_size, kv_cache)
            if hasattr(F, "residual_rms_norm"):
                x, mlp_in = F.residual_rms_norm(x, attn_out, eps=1e-6, out_dtype=COMPUTE_DTYPE)
            else:
                x = x + (attn_out.float() if x.dtype == fire.float32 else attn_out)
                mlp_in = norm(x).to(COMPUTE_DTYPE)
            return self.mlp(mlp_in, residual=x)
        if skip is not None:
            x = skip[1] * x + skip[2] * skip[0]
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64, device=None):
        """
        Pass device="meta" to allocate shapes/dtypes without data, or a target device directly.
        Actual parameter values and rotary embeddings are initialized in init_weights().
        """
        super().__init__()
        self.config = config
        # Compute per-layer window sizes for sliding window attention
        # window_size is (left, right) tuple: (-1, 0) for full context, (N, 0) for sliding window
        self.window_sizes = self._compute_window_sizes(config)
        # Pad vocab for efficiency (DDP, tensor cores). This is just an optimization - outputs are cropped in forward().
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd, device=device),
            "h": nn.ModuleList([Block(config, layer_idx, device=device) for layer_idx in range(config.n_layer)]),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False, device=device)
        # Per-layer learnable scalars (inspired by modded-nanogpt)
        # resid_lambdas: scales the residual stream at each layer (init 1.0 = neutral)
        # x0_lambdas: blends initial embedding back in at each layer (init 0.0 = disabled)
        # Separate parameters so they can have different optimizer treatment
        self.resid_lambdas = nn.Parameter(fire.ones(config.n_layer, device=device))   # fake init, real init in init_weights()
        self.x0_lambdas = nn.Parameter(fire.zeros(config.n_layer, device=device))     # fake init, real init in init_weights()
        # Smear: mix previous token's embedding into current token (cheap bigram-like info)
        self.smear_gate = Linear(24, 1, bias=False, device=device)
        self.smear_lambda = nn.Parameter(fire.zeros(1, device=device))
        # Backout: subtract cached mid-layer residual before final norm to remove low-level features
        self.backout_lambda = nn.Parameter(0.2 * fire.ones(1, device=device))
        # Value embeddings (ResFormer-style): alternating layers, last layer always included
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim, device=device) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        # To support meta device initialization, we init the rotary embeddings here, but it's just "fake" meta tensors only.
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them by 10X, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.sequence_len * 10 # 10X over-compute should be enough, TODO make nicer?
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim, device=device)
        self.register_buffer("cos", cos, persistent=False) # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("backout_one", fire.ones((), dtype=fire.float32, device=device), persistent=False)

    @fire.no_grad()
    def init_weights(self):
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):     normal, std=1.0
        lm_head:             normal, std=0.001
        for each block:
            attn.c_q:        uniform, std=1/sqrt(n_embd)
            attn.c_k:        uniform, std=1/sqrt(n_embd)
            attn.c_v:        uniform, std=1/sqrt(n_embd)
            attn.c_proj:     zeros
            mlp.c_fc:        uniform, std=1/sqrt(n_embd)
            mlp.c_proj:      zeros
        """
        if str(self.get_device()) == "meta":
            return

        # Embedding and unembedding
        fire.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        fire.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        for block in self.transformer.h:
            fire.nn.init.uniform_(block.attn.c_q.weight, -s, s) # weights use Uniform to avoid outliers
            fire.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            fire.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            fire.nn.init.zeros_(block.attn.c_proj.weight) # projections are zero
            fire.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)  # 0.4x init scale for c_fc
            fire.nn.init.zeros_(block.mlp.c_proj.weight)

        # Per-layer scalars
        # Per-layer resid init: stronger residual at early layers, weaker at deep layers
        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
        # Decaying x0 init: earlier layers get more input embedding blending
        for i in range(n_layer):
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

        # Smear/backout scalars and smear gate must be explicitly initialized
        fire.nn.init.zeros_(self.smear_lambda)
        fire.nn.init.constant_(self.backout_lambda, 0.2)
        fire.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

        # Value embeddings (init like c_v: uniform with same std)
        for ve in self.value_embeds.values():
            fire.nn.init.uniform_(ve.weight, -s, s)

        # Gate weights init with small positive values so gates start slightly above neutral
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                fire.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)

        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim, device=self.get_device())
        self.cos, self.sin = cos, sin
        self.backout_one = fire.ones((), dtype=fire.float32, device=self.get_device())

        # Cast embeddings to COMPUTE_DTYPE: optimizer can tolerate reduced-precision
        # embeddings and it saves memory. Exception: fp16 requires fp32 embeddings
        # because GradScaler cannot unscale fp16 gradients.
        if COMPUTE_DTYPE != fire.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=100000, device=None):
        # TODO: bump base theta more? e.g. 100K is more common more recently
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        # stride the channels
        channel_range = fire.arange(0, head_dim, 2, dtype=fire.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        # stride the time steps
        t = fire.arange(seq_len, dtype=fire.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = fire.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(COMPUTE_DTYPE), sin.to(COMPUTE_DTYPE)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    def _compute_window_sizes(self, config):
        """
        Compute per-layer window sizes for sliding window attention.

        Returns list of (left, right) tuples for FA3's window_size parameter:
        - left: how many tokens before current position to attend to (-1 = unlimited)
        - right: how many tokens after current position to attend to (0 for causal)

        Pattern string is tiled across layers. Final layer always gets L (full context).
        Characters: L=long (full context), S=short (quarter context)
        """
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
        # Map characters to window sizes
        long_window = config.sequence_len
        short_window = -(-long_window // 4 // 128) * 128  # ceil to FA3 tile size (2048 -> 768)
        char_to_window = {
            "L": (long_window, 0),
            "S": (short_window, 0),
        }
        # Tile pattern across layers
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        # Final layer always gets full context
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def named_modules(self, prefix=""):
        def _walk(mod, pfx):
            yield pfx, mod
            children = mod.named_children() if hasattr(mod, "named_children") else mod._iter_children()
            for name, child in children:
                child_prefix = f"{pfx}.{name}" if pfx else name
                yield from _walk(child, child_prefix)
        yield from _walk(self, prefix)

    def modules(self):
        for _, m in self.named_modules():
            yield m

    def get_submodule(self, target):
        if target == "":
            return self
        mod = self
        for atom in target.split("."):
            if isinstance(mod, nn.ModuleDict):
                mod = mod[atom]
            elif hasattr(mod, "_modules_list"):
                mod = mod[int(atom)]
            else:
                mod = getattr(mod, atom)
        return mod

    def zero_grad(self, set_to_none=True):
        for p in self.parameters():
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def estimate_flops(self):
        """
        Return the estimated FLOPs per token for the model (forward + backward).
        Each matmul weight parameter contributes 2 FLOPs (multiply *, accumulate +) in forward, and 2X that in backward => 2+4=6.
        Cleanest explanation of this: https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4
        On top of that, 12 * h * q * effective_seq_len accounts for key @ query matmul flops inside attention.
        With sliding windows, effective_seq_len varies per layer (capped by window size).
        Ref: https://arxiv.org/abs/2204.02311 (PaLM paper).
        This is ~1% off from the exact formulas of Chinchilla paper, the difference is:
        - Chinchilla counts the embedding layer as flops (? weird, it's just a lookup => we ignore)
        - Chinchilla counts exp/sum/divide in attention softmax as flops (a little sus and very tiny => we ignore)
        """
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Sum attention FLOPs per layer, accounting for sliding window
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]  # (left, right) tuple, we use left
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        num_flops_per_token = 6 * self.num_matmul_params() + attn_flops
        return num_flops_per_token

    def num_matmul_params(self):
        """
        The number of parameters that participate in matmuls with the token stream,
        i.e. contribute 2 FLOPs/param to the forward pass. Counted structurally: every
        matmul in this model goes through the Linear class, while non-matmul params
        (embeddings = lookups, per-layer scalars) are nn.Embedding or raw Parameters.
        """
        matmul_params = sum(m.weight.numel() for m in self.modules() if isinstance(m, nn.Linear) or type(m).__name__ == "Float8Linear")
        return matmul_params

    def estimate_decode_flops(self, context_len):
        """
        Forward FLOPs to decode one token at a given context length during inference:
        2 FLOPs per matmul param, plus attention over min(context, window) per layer.
        """
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = sum(4 * h * q * min(context_len, window) for window, _ in self.window_sizes)
        decode_flops = 2 * self.num_matmul_params() + attn_flops
        return decode_flops

    def estimate_prefill_flops(self, num_tokens):
        """Forward FLOPs to prefill a prompt: causal, so token t attends to min(t, window)."""
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = 0
        for window, _ in self.window_sizes:
            w = min(window, num_tokens)
            attended_tokens = w * (w + 1) // 2 + (num_tokens - w) * w # ramp up to w, then flat
            attn_flops += 4 * h * q * attended_tokens
        prefill_flops = 2 * self.num_matmul_params() * num_tokens + attn_flops
        return prefill_flops

    def kv_bytes_per_token(self):
        """Bytes to *store* one token of KV cache during inference, per row (all layers)."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize # the KV cache is kept in the compute dtype
        return self.config.n_layer * 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes

    def kv_read_bytes(self, context_len):
        """Bytes of KV cache *read* by one decode step at a given context length, per row.
        Sliding window layers only attend to (and read) the last `window` tokens."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize
        total = 0
        for window, _ in self.window_sizes:
            total += 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes * min(context_len, window)
        return total

    def num_scaling_params(self):
        """
        Return detailed parameter counts for scaling law analysis.
        Different papers use different conventions:
        - Kaplan et al. excluded embedding parameters
        - Chinchilla included all parameters
        Ref: https://arxiv.org/abs/2203.15556 (Chinchilla paper)
        Ref: https://arxiv.org/abs/2001.08361 (Kaplan et al. original scaling laws paper)

        Returns a dict with counts for each parameter group, so downstream analysis
        can experiment with which combination gives the cleanest scaling laws.
        """
        # Count each group separately (mirrors the grouping in setup_optimizers)
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            'wte': wte,
            'value_embeds': value_embeds,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': total,
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.0, scalar_lr=0.5):
        model_dim = self.config.n_embd

        # Separate out all parameters into groups
        matrix_params = list(self.transformer.h.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params) + len(smear_params)

        # Scale the LR for the AdamW parameters by ∝1/√dmodel (tuned for 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        # Build param_groups with all required fields explicit
        param_groups = [
            # AdamW groups (embeddings, lm_head, scalars)
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale * 0.5, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),  # higher beta1 for x0
            dict(kind='adamw', params=smear_params, lr=scalar_lr * 0.4, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        # Muon groups (matrix params, grouped by shape for stacking)
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay,
            ))

        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        gs_getter = lambda: float(getattr(getattr(optimizer, "_fire_scaler", None), "grad_scale", 1.0))
        fire.optim.install_multi_adamw(optimizer, grad_scale_getter=gs_getter)
        import fire.distributed as dist
        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else get_dist_info()[3]
        if world_size == 1 and hasattr(fire.optim, "install_multi_muon"):
            fire.optim.install_multi_muon(optimizer, grad_scale_getter=gs_getter)
        return optimizer

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean', last_logits_only=False):
        B, T = idx.size()

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == COMPUTE_DTYPE, f"Rotary embeddings must be in {COMPUTE_DTYPE}, got {self.cos.dtype}"
        # Use device-resident KV cache cursor on CUDA to avoid per-step host sync.
        use_fa3 = _flash_attention.USE_FA3 or getattr(flash_attn, "USE_FA3", False)
        use_device_rope_cursor = (
            kv_cache is not None
            and _is_cuda_tensor(idx)
            and hasattr(kv_cache, "cache_seqlens")
            and hasattr(F, "qk_rope_rms_norm")
            and not use_fa3
        )
        if use_device_rope_cursor:
            cos_sin = (self.cos, self.sin, kv_cache.cache_seqlens)
        else:
            T0 = 0 if kv_cache is None else kv_cache.get_pos()
            cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T] # truncate cache to current sequence length

        # Embed the tokens
        use_embedding_cast = hasattr(F, "embedding_cast") and _is_cuda_tensor(idx)
        if use_embedding_cast:
            x = F.embedding_cast(idx, self.transformer.wte.weight, out_dtype=COMPUTE_DTYPE)
        else:
            x = self.transformer.wte(idx) # embed current token
            x = x.to(COMPUTE_DTYPE) # ensure activations are in compute dtype (no-op usually, but active for fp16 code path)
        x = norm(x)

        # Smear: mix previous token's embedding into current position (cheap bigram info)
        if kv_cache is None:
            # Training / naive generate: full sequence available, use fast slice
            assert T > 1, "Training forward pass should have T > 1"
            gate = self.smear_lambda.to(x.dtype) * fire.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = fire.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            # KV cache inference: update prev_embedding in-place when buffer shape matches so
            # CUDA Graph replay advances smear state without rebinding device pointers.
            x_last = x[:, -1:, :]
            if T > 1:
                gate = self.smear_lambda.to(x.dtype) * fire.sigmoid(self.smear_gate(x[:, 1:, :24]))
                x = fire.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
                if (
                    kv_cache.prev_embedding is not None
                    and tuple(kv_cache.prev_embedding.shape) == tuple(x_last.shape)
                    and kv_cache.prev_embedding.dtype == x_last.dtype
                ):
                    kv_cache.prev_embedding.copy_(x_last)
                else:
                    kv_cache.prev_embedding = x_last.clone()
                kv_cache.has_prev_embedding = True
            else:
                has_prev = getattr(kv_cache, "has_prev_embedding", kv_cache.prev_embedding is not None)
                x_pre_smear = kv_cache.prev_embedding if has_prev else None
                if x_pre_smear is not None:
                    gate = self.smear_lambda.to(x.dtype) * fire.sigmoid(self.smear_gate(x[:, :, :24]))
                    x_next = x + gate * x_pre_smear
                    x_pre_smear.copy_(x_last)
                    x = x_next
                else:
                    if (
                        kv_cache.prev_embedding is not None
                        and tuple(kv_cache.prev_embedding.shape) == tuple(x_last.shape)
                        and kv_cache.prev_embedding.dtype == x_last.dtype
                    ):
                        kv_cache.prev_embedding.copy_(x_last)
                    else:
                        kv_cache.prev_embedding = x_last.clone()
                    kv_cache.has_prev_embedding = True

        if COMPUTE_DTYPE == fire.float16:
            x = x.float()

        # Forward the trunk of the Transformer
        x0 = x  # save initial normalized embedding for x0 residual
        n_layer = self.config.n_layer
        backout_layer = n_layer // 2  # cache at halfway point
        x_backout = None
        use_fused_block = COMPUTE_DTYPE in (fire.float16, fire.bfloat16) and hasattr(F, "mix_rms_norm")
        for i, block in enumerate(self.transformer.h):
            key = str(i)
            if key in self.value_embeds:
                ve_mod = self.value_embeds[key]
                ve = F.embedding_cast(idx, ve_mod.weight, out_dtype=COMPUTE_DTYPE) if use_embedding_cast else ve_mod(idx).to(COMPUTE_DTYPE)
            else:
                ve = None
            if use_fused_block:
                skip = (x0, self.resid_lambdas[i], self.x0_lambdas[i])
                x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache, skip=skip)
            else:
                x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
                x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)
            if i == backout_layer:
                x_backout = x
        if last_logits_only and targets is None and x.size(1) > 1:
            x = x[:, -1:, :].contiguous()
            if x_backout is not None:
                x_backout = x_backout[:, -1:, :].contiguous()
        # Subtract mid-layer residual to remove low-level features before logit projection
        if x_backout is not None and use_fused_block:
            _, x = F.mix_rms_norm(x, x_backout, self.backout_one, -self.backout_lambda[0], eps=1e-6, out_dtype=COMPUTE_DTYPE)
        else:
            if x_backout is not None:
                x = x - self.backout_lambda.to(x.dtype) * x_backout
            x = norm(x).to(COMPUTE_DTYPE)

        # Forward the lm_head (compute logits)
        softcap = 15 # smoothly cap the logits to the range [-softcap, softcap]
        logits = self.lm_head(x) # (B, T, padded_vocab_size) <- very big tensor, large amount of memory
        if logits.size(-1) != self.config.vocab_size:
            logits = logits[..., :self.config.vocab_size] # slice to remove padding

        if (
            targets is not None
            and hasattr(F, "softcap_cross_entropy")
            and _is_cuda_tensor(logits)
            and logits.dtype in (fire.float16, fire.bfloat16)
        ):
            return F.softcap_cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                cap=float(softcap),
                ignore_index=-1,
                reduction=loss_reduction,
            )

        if hasattr(F, "logit_softcap"):
            logits = F.logit_softcap(logits, softcap)
        else:
            logits = logits.float() # switch to fp32 for logit softcap and loss computation
            logits = softcap * fire.tanh(logits / softcap) # squash the logits

        if targets is not None:
            # training: given the targets, compute and return the loss
            # TODO experiment with chunked cross-entropy?
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        else:
            # inference: just return the logits directly
            return logits

    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """
        Naive autoregressive streaming inference.
        To make it super simple, let's assume:
        - batch size is 1
        - ids and the yielded tokens are simple Python lists and ints
        """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = fire.Generator()
            rng.manual_seed(seed)
        ids = fire.tensor([tokens], dtype=fire.long, device=device) # add batch dim
        for _ in range(max_tokens):
            with fire.inference_mode():
                logits = self.forward(ids, last_logits_only=True) # (B, 1, vocab_size)
                logits = logits[:, -1, :] # (B, vocab_size)
                if top_k is not None and top_k > 0:
                    v, _ = fire.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                if temperature > 0:
                    logits = logits / temperature
                    probs = F.softmax(logits, dim=-1)
                    next_ids = fire.multinomial(probs, num_samples=1, generator=rng)
                else:
                    next_ids = fire.argmax(logits, dim=-1, keepdim=True)
                ids = fire.cat((ids, next_ids.to(ids.dtype)), dim=1)
                token = next_ids.item()
            yield token
