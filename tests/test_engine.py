"""
Test Engine class. Example run:

python -m pytest tests/test_engine.py -v
"""

import fire
from nanochat.engine import KVCache, Engine
from dataclasses import dataclass


# Mock classes for testing Engine without loading a real model

@dataclass
class MockConfig:
    """Minimal config for Engine tests."""
    n_kv_head: int = 4
    n_head: int = 4
    n_embd: int = 64
    n_layer: int = 2
    sequence_len: int = 128


class MockModel:
    """
    Mock model that returns uniform logits over the vocab.
    This ensures that with temperature > 0, different samples should
    (with very high probability) produce different tokens.
    """
    def __init__(self, vocab_size=262):  # 256 bytes + 6 special tokens
        self.vocab_size = vocab_size
        self.config = MockConfig()
        self._device = fire.device("cpu")

    def get_device(self):
        return self._device

    def forward(self, ids, kv_cache=None):
        """Return uniform logits so sampling is spread across vocab."""
        B, T = ids.shape
        # With FA3, flash_attn_with_kvcache updates cache in-place and we advance position
        if kv_cache is not None:
            kv_cache.advance(T)
        # Uniform logits -> equal probability for all tokens
        logits = fire.zeros(B, T, self.vocab_size)
        return logits


class ByteTokenizer:
    """
    Simple byte-level tokenizer for testing.
    Tokens 0-255 are raw bytes, 256+ are special tokens.
    """
    def __init__(self):
        # Special tokens start at 256
        self._special_tokens = {
            "<|python_start|>": 256,
            "<|python_end|>": 257,
            "<|output_start|>": 258,
            "<|output_end|>": 259,
            "<|assistant_end|>": 260,
            "<|bos|>": 261,
        }
        self._bos = 261

    def encode_special(self, s):
        return self._special_tokens[s]

    def get_bos_token_id(self):
        return self._bos

    def encode(self, s, prepend=None):
        tokens = list(s.encode("utf-8"))  # bytes 0-255
        if prepend is not None:
            tokens = [prepend] + tokens
        return tokens

    def decode(self, tokens):
        # Filter out special tokens before decoding
        byte_tokens = [t for t in tokens if t < 256]
        return bytes(byte_tokens).decode("utf-8", errors="replace")

def test_kv_cache_basic():
    """Test basic KVCache functionality for FA3."""
    batch_size = 2
    num_heads = 3
    seq_len = 64
    head_dim = 5
    num_layers = 6

    kv_cache = KVCache(
        batch_size=batch_size,
        num_heads=num_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        num_layers=num_layers,
        device="cpu",
        dtype=fire.float32,
    )

    # Check initial state
    assert kv_cache.get_pos() == 0
    assert kv_cache.k_cache.shape == (num_layers, batch_size, seq_len, num_heads, head_dim)
    assert kv_cache.v_cache.shape == (num_layers, batch_size, seq_len, num_heads, head_dim)

    # Test advance
    kv_cache.advance(10)
    assert kv_cache.get_pos() == 10

    kv_cache.advance(5)
    assert kv_cache.get_pos() == 15

    # Test reset
    kv_cache.reset()
    assert kv_cache.get_pos() == 0

    # Test get_layer_cache returns correct views
    k_layer0, v_layer0 = kv_cache.get_layer_cache(0)
    assert k_layer0.shape == (batch_size, seq_len, num_heads, head_dim)
    assert v_layer0.shape == (batch_size, seq_len, num_heads, head_dim)


def test_kv_cache_prefill():
    """Test KVCache.prefill() copies data correctly."""
    batch_size = 1
    num_heads = 4
    head_dim = 8
    num_layers = 2

    # Create source cache and advance it
    src_cache = KVCache(
        batch_size=batch_size, num_heads=num_heads, seq_len=32,
        head_dim=head_dim, num_layers=num_layers, device="cpu", dtype=fire.float32,
    )
    # Write some data to source cache
    src_cache.k_cache[0, 0, :16, :, :] = 1.0
    src_cache.v_cache[0, 0, :16, :, :] = 2.0
    src_cache.advance(16)

    # Create destination cache with larger seq_len
    dst_cache = KVCache(
        batch_size=batch_size, num_heads=num_heads, seq_len=64,
        head_dim=head_dim, num_layers=num_layers, device="cpu", dtype=fire.float32,
    )

    # Prefill
    dst_cache.prefill(src_cache)

    # Check position was copied
    assert dst_cache.get_pos() == 16

    # Check data was copied
    assert (dst_cache.k_cache[0, 0, :16, :, :] == 1.0).all()
    assert (dst_cache.v_cache[0, 0, :16, :, :] == 2.0).all()


def test_multi_sample_first_token_diversity():
    """
    Test that when generating multiple samples, each sample gets an independently
    sampled first token (not a broadcast of the same token to all rows).

    Previously, the first token after prefill was sampled once and broadcast to all
    rows, causing all samples to start identically. The fix expands the prefill logits
    to num_samples and samples independently for each row.

    With uniform logits over 262 tokens and 16 samples, the probability that all
    samples independently pick the same token is (1/262)^15 ≈ 10^-36. So if they're
    all identical, it indicates tokens are being broadcast instead of independently sampled.
    """
    model = MockModel(vocab_size=262)
    tokenizer = ByteTokenizer()
    engine = Engine(model, tokenizer)

    # Generate 16 samples with temperature=1.0 (stochastic sampling)
    prompt_tokens = [261, 72, 101, 108, 108, 111]  # <bos> + "Hello"
    num_samples = 16

    # Collect the first generated token from each sample
    first_tokens = []
    gen = engine.generate(
        prompt_tokens,
        num_samples=num_samples,
        max_tokens=1,  # We only need the first token
        temperature=1.0,
        seed=42,
    )
    for token_column, token_masks in gen:
        first_tokens = token_column  # This is the first (and only) yield

    # With uniform distribution and 16 samples, they should NOT all be identical
    # If they are all identical, the bug exists (broadcasting instead of sampling)
    unique_tokens = set(first_tokens)
    assert len(unique_tokens) > 1, (
        f"All {num_samples} samples got the same first token ({first_tokens[0]}). "
        f"With uniform logits, this is statistically impossible (~10^-36 probability) "
        f"unless tokens are being broadcast instead of independently sampled."
    )


def test_seed_reproducibility():
    """Same seed must produce identical output."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]  # <bos> + "Hello"

    for seed in [1, 42, 123, 999]:
        r1, _ = engine.generate_batch(prompt, max_tokens=5, seed=seed)
        r2, _ = engine.generate_batch(prompt, max_tokens=5, seed=seed)
        r3, _ = engine.generate_batch(prompt, max_tokens=5, seed=seed)
        assert r1 == r2 == r3, "Same seed must produce identical output for the same prompt."


def test_temperature_zero_determinism():
    """Temperature=0 is deterministic regardless of seed."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]

    r1, _ = engine.generate_batch(prompt, temperature=0.0, max_tokens=5, seed=1)
    r2, _ = engine.generate_batch(prompt, temperature=0.0, max_tokens=5, seed=42)
    r3, _ = engine.generate_batch(prompt, temperature=0.0, max_tokens=5, seed=123)
    assert r1 == r2 == r3, "Temperature=0 must result in the same output for the same prompt regardless of seed."


def test_max_tokens_respected():
    """Generation stops at max_tokens limit."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]

    for max_tokens in [1, 4, 16, 64]:
        results, _ = engine.generate_batch(prompt, max_tokens=max_tokens)
        num_generated_tokens = len(results[0]) - len(prompt)
        assert num_generated_tokens <= max_tokens, f"Generated {num_generated_tokens} tokens, expected max_tokens={max_tokens} or less."


def test_num_samples_count():
    """num_samples=N produces exactly N sequences."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]

    for num_samples in [1, 4, 16, 64]:
        results, _ = engine.generate_batch(prompt, num_samples=num_samples, max_tokens=3)
        assert len(results) == num_samples, f"Expected {num_samples} sequences from {num_samples} samples, got {len(results)}"


def test_different_seeds_introduce_variation_when_temperature_nonzero():
    """With temperature > 0, different seeds should introduce sampling variation."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]  # <bos> + "Hello"

    outputs = set()

    for seed in [1, 42, 123, 999, 1000, 1001, 1002, 1003, 1004, 1005]:
        results, _ = engine.generate_batch(
            prompt,
            temperature=1.0,
            max_tokens=5,
            seed=seed,
        )
        outputs.add(tuple(results[0]))

    # Sanity check: sampling actually introduces variation
    assert len(outputs) > 1, "All seeds produced the same output which is statistically highly improbable."


def test_engine_no_extra_forward_after_last_token():
    """Engine must stop after yielding max_tokens without running an extra decode forward pass."""
    class CountingModel(MockModel):
        def __init__(self):
            super().__init__()
            self.forward_calls = 0

        def forward(self, ids, kv_cache=None):
            self.forward_calls += 1
            return super().forward(ids, kv_cache=kv_cache)

    prompt = [261, 72, 101, 108]
    for max_tokens in (1, 4):
        model = CountingModel()
        engine = Engine(model, ByteTokenizer())
        out = list(engine.generate(prompt, num_samples=2, max_tokens=max_tokens, temperature=0.0))
        assert len(out) == max_tokens
        assert model.forward_calls == max_tokens, (
            f"Expected {max_tokens} forward calls (1 prefill + {max_tokens - 1} decode), got {model.forward_calls}"
        )


def test_engine_matches_gpt_generate_with_smear_and_sliding_window():
    """Engine greedy decode with in-place smear + sliding-window KV cache matches GPT.generate exactly."""
    from nanochat.gpt import GPT, GPTConfig

    cfg = GPTConfig(
        sequence_len=32,
        vocab_size=64,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        window_pattern="SL",
    )
    model = GPT(cfg, device="cpu")
    model.init_weights()
    # Activate non-zero smear so prev_embedding state transitions are exercised across steps.
    with fire.no_grad():
        model.smear_lambda.fill_(0.25)
        model.smear_gate.weight.fill_(0.1)

    class SmallTok:
        def encode_special(self, s):
            return {"<|python_start|>": 100, "<|python_end|>": 101, "<|output_start|>": 102,
                    "<|output_end|>": 103, "<|assistant_end|>": 104, "<|bos|>": 105}[s]
        def get_bos_token_id(self):
            return 105
        def encode(self, s):
            return [ord(c) % 50 for c in s]
        def decode(self, toks):
            return ""

    engine = Engine(model, SmallTok())
    for prompt in ([0, 1, 2, 3, 4], [0, 5, 6, 7]):
        ref_tokens = list(model.generate(prompt, max_tokens=8, temperature=0.0))
        eng_tokens = [col[0] for col, _ in engine.generate(prompt, num_samples=1, max_tokens=8, temperature=0.0)]
        assert eng_tokens == ref_tokens, f"Engine decode mismatch for prompt {prompt}: {eng_tokens} != {ref_tokens}"


def test_engine_cuda_graph_workspace_lifecycle_mocked(monkeypatch):
    """Verify step-1 warmup -> step-2 capture+replay -> step-3+ replay -> reuse & early-break release."""
    from types import SimpleNamespace
    from nanochat.gpt import GPT, GPTConfig

    cfg = GPTConfig(sequence_len=32, vocab_size=64, n_layer=2, n_head=4, n_kv_head=2, n_embd=32, window_pattern="SL")
    model = GPT(cfg, device="cpu")
    model.init_weights()
    with fire.no_grad():
        model.smear_lambda.fill_(0.2)
        model.smear_gate.weight.fill_(0.05)

    class SmallTok:
        def encode_special(self, s):
            return {"<|python_start|>": 100, "<|python_end|>": 101, "<|output_start|>": 102,
                    "<|output_end|>": 103, "<|assistant_end|>": 104, "<|bos|>": 105}[s]
        def get_bos_token_id(self):
            return 105
        def encode(self, s):
            return [ord(c) % 50 for c in s]
        def decode(self, toks):
            return ""

    events = []
    engine = Engine(model, SmallTok())
    real_forward = model.forward

    class FakeCUDAGraph:
        def __init__(self, device=None):
            self.device = device
            self.replays = 0
            self._ws = None
            events.append("new")

        def replay(self):
            self.replays += 1
            events.append("replay")
            ws = self._ws
            out = real_forward(ws.ids_buf, kv_cache=ws.kv_cache)[:, -1, :]
            ws.logits_buf.copy_(out)

    class FakeCaptureCtx:
        def __init__(self, g):
            self._g = g
            self._saved_seqlens = None
            self._saved_prev = None
            self._saved_k = None
            self._saved_v = None

        def __enter__(self):
            events.append("capture_begin")
            ws = next(iter(engine._decode_workspaces.values()))
            self._g._ws = ws
            self._saved_seqlens = ws.kv_cache.cache_seqlens.clone()
            self._saved_prev = ws.kv_cache.prev_embedding.clone()
            self._saved_k = ws.kv_cache.k_cache.clone()
            self._saved_v = ws.kv_cache.v_cache.clone()
            return self._g

        def __exit__(self, exc_type, exc_val, exc_tb):
            # Emulate real CUDA stream capture where recording does not mutate GPU state until replay().
            ws = self._g._ws
            ws.kv_cache.cache_seqlens.copy_(self._saved_seqlens)
            ws.kv_cache.prev_embedding.copy_(self._saved_prev)
            ws.kv_cache.k_cache.copy_(self._saved_k)
            ws.kv_cache.v_cache.copy_(self._saved_v)
            events.append("capture_end")

    fake_cuda = SimpleNamespace(
        synchronize=lambda: events.append("sync"),
        CUDAGraph=FakeCUDAGraph,
        cuda_graph=FakeCaptureCtx,
    )
    monkeypatch.setattr(fire, "cuda", fake_cuda, raising=False)
    monkeypatch.setattr(engine, "_can_use_cuda_graph", lambda _dev, _dt: True)

    prompt1 = [0, 1, 2, 3, 4]
    ref1 = list(model.generate(prompt1, max_tokens=5, temperature=0.0))
    got1 = [col[0] for col, _ in engine.generate(prompt1, num_samples=1, max_tokens=5, temperature=0.0)]
    assert got1 == ref1
    # 5 generated tokens => 4 decode steps: step1 warmup, step2 capture+replay, step3 replay, step4 replay.
    assert events == ["sync", "new", "capture_begin", "capture_end", "replay", "replay", "replay"]
    ws = next(iter(engine._decode_workspaces.values()))
    assert ws.captured is True and ws.in_use is False

    # Second prompt reuses the already-captured graph immediately on decode step 1 with zero re-capture.
    events.clear()
    prompt2 = [0, 9, 10, 11]
    ref2 = list(model.generate(prompt2, max_tokens=4, temperature=0.0))
    got2 = [col[0] for col, _ in engine.generate(prompt2, num_samples=1, max_tokens=4, temperature=0.0)]
    assert got2 == ref2
    assert events == ["replay", "replay", "replay"]
    assert ws.in_use is False

    # Early generator break must release ws.in_use via finally.
    gen = engine.generate(prompt2, num_samples=1, max_tokens=4, temperature=0.0)
    next(gen)
    gen.close()
    assert ws.in_use is False

    # In-place weight mutation (e.g. load_state_dict / init_weights) must invalidate signature and evict stale graph.
    old_key = ws.key
    with fire.no_grad():
        model.smear_lambda.fill_(0.35)
    events.clear()
    ref3 = list(model.generate(prompt2, max_tokens=4, temperature=0.0))
    got3 = [col[0] for col, _ in engine.generate(prompt2, num_samples=1, max_tokens=4, temperature=0.0)]
    assert got3 == ref3
    assert old_key not in engine._decode_workspaces
    assert len(engine._decode_workspaces) == 1
    assert events == ["sync", "new", "capture_begin", "capture_end", "replay", "replay"]


def test_gpt_forward_last_logits_only_parity_and_kv_cache():
    """Prefill with last_logits_only=True matches full forward[:, -1:, :] and KVCache state exactly."""
    from nanochat.gpt import GPT, GPTConfig

    fire.manual_seed(7)
    cfg = GPTConfig(
        sequence_len=32,
        vocab_size=50,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        window_pattern="SSSL",
    )
    model = GPT(cfg, device="cpu")
    model.init_weights()
    with fire.no_grad():
        model.smear_lambda.fill_(0.3)
        model.smear_gate.weight.fill_(0.15)
        model.backout_lambda.fill_(0.25)
        for block in model.transformer.h:
            fire.nn.init.uniform_(block.attn.c_proj.weight, -0.05, 0.05)
            fire.nn.init.uniform_(block.mlp.c_proj.weight, -0.05, 0.05)

    B, T = 2, 10
    idx = fire.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]],
        dtype=fire.long,
        device="cpu",
    )
    kv_kwargs = dict(
        batch_size=B,
        num_heads=cfg.n_kv_head,
        seq_len=16,
        head_dim=cfg.n_embd // cfg.n_head,
        num_layers=cfg.n_layer,
        device="cpu",
        dtype=model.cos.dtype,
    )
    kv_full = KVCache(**kv_kwargs)
    kv_last = KVCache(**kv_kwargs)

    with fire.inference_mode():
        logits_full = model.forward(idx, kv_cache=kv_full, last_logits_only=False)
        logits_last = model.forward(idx, kv_cache=kv_last, last_logits_only=True)

    assert tuple(logits_last.shape) == (B, 1, cfg.vocab_size)
    assert (logits_last - logits_full[:, -1:, :]).abs().reshape(-1).max().item() == 0.0
    assert (kv_last.k_cache - kv_full.k_cache).abs().reshape(-1).max().item() == 0.0
    assert (kv_last.v_cache - kv_full.v_cache).abs().reshape(-1).max().item() == 0.0
    assert kv_last.cache_seqlens.tolist() == kv_full.cache_seqlens.tolist()
    assert kv_last.prev_embedding is not None and kv_full.prev_embedding is not None
    assert (kv_last.prev_embedding - kv_full.prev_embedding).abs().reshape(-1).max().item() == 0.0

    # Also verify no-cache forward (used by GPT.generate) matches exactly.
    with fire.inference_mode():
        nocache_full = model.forward(idx, last_logits_only=False)
        nocache_last = model.forward(idx, last_logits_only=True)
    assert tuple(nocache_last.shape) == (B, 1, cfg.vocab_size)
    assert (nocache_last - nocache_full[:, -1:, :]).abs().reshape(-1).max().item() == 0.0

    # Verify Engine detects both explicit last_logits_only and **kwargs forwarding subclasses.
    class KwargsGPT(GPT):
        def __init__(self, config):
            super().__init__(config, device="cpu")
            self.seen_last_logits_only = []

        def forward(self, idx, kv_cache=None, **kwargs):
            self.seen_last_logits_only.append(kwargs.get("last_logits_only"))
            return super().forward(idx, kv_cache=kv_cache, **kwargs)

    kw_model = KwargsGPT(cfg)
    kw_model.init_weights()
    kw_engine = Engine(kw_model, ByteTokenizer())
    assert kw_engine._supports_last_logits_only is True
    with fire.inference_mode():
        kw_out = kw_engine._forward_last_logits(idx[:1], kv_cache=None)
    assert tuple(kw_out.shape) == (1, cfg.vocab_size)
    assert kw_model.seen_last_logits_only == [True]


def test_engine_cuda_graph_with_graph_only_api(monkeypatch):
    """Engine must capture and replay CUDAGraph when fire.cuda exposes only graph (without cuda_graph)."""
    from nanochat.flash_attention import flash_attn
    from nanochat.gpt import GPT, GPTConfig

    cfg = GPTConfig(sequence_len=32, vocab_size=64, n_layer=2, n_head=4, n_kv_head=2, n_embd=32, window_pattern="SL")
    model = GPT(cfg, device="cpu")
    model.init_weights()
    with fire.no_grad():
        model.smear_lambda.fill_(0.2)
        model.smear_gate.weight.fill_(0.05)

    class SmallTok:
        def encode_special(self, s):
            return {"<|python_start|>": 100, "<|python_end|>": 101, "<|output_start|>": 102,
                    "<|output_end|>": 103, "<|assistant_end|>": 104, "<|bos|>": 105}[s]
        def get_bos_token_id(self):
            return 105
        def encode(self, s):
            return [ord(c) % 50 for c in s]
        def decode(self, toks):
            return ""

    events = []
    engine = Engine(model, SmallTok())
    real_forward = model.forward

    class FakeCUDAGraph:
        def __init__(self, device=None):
            self.device = device
            self._ws = None
            events.append("new")

        def replay(self):
            events.append("replay")
            ws = self._ws
            out = real_forward(ws.ids_buf, kv_cache=ws.kv_cache, last_logits_only=True)[:, -1, :]
            ws.logits_buf.copy_(out)

    class FakeCaptureCtx:
        def __init__(self, g):
            self._g = g
            self._saved_seqlens = None
            self._saved_prev = None
            self._saved_k = None
            self._saved_v = None

        def __enter__(self):
            events.append("capture_begin")
            ws = next(iter(engine._decode_workspaces.values()))
            self._g._ws = ws
            self._saved_seqlens = ws.kv_cache.cache_seqlens.clone()
            self._saved_prev = ws.kv_cache.prev_embedding.clone()
            self._saved_k = ws.kv_cache.k_cache.clone()
            self._saved_v = ws.kv_cache.v_cache.clone()
            return self._g

        def __exit__(self, exc_type, exc_val, exc_tb):
            ws = self._g._ws
            ws.kv_cache.cache_seqlens.copy_(self._saved_seqlens)
            ws.kv_cache.prev_embedding.copy_(self._saved_prev)
            ws.kv_cache.k_cache.copy_(self._saved_k)
            ws.kv_cache.v_cache.copy_(self._saved_v)
            events.append("capture_end")

    monkeypatch.setattr(flash_attn, "USE_FA3", False, raising=False)
    monkeypatch.setattr(fire.cuda, "synchronize", lambda: events.append("sync"), raising=False)
    monkeypatch.setattr(fire.cuda, "CUDAGraph", FakeCUDAGraph, raising=False)
    monkeypatch.setattr(fire.cuda, "graph", FakeCaptureCtx, raising=False)
    monkeypatch.delattr(fire.cuda, "cuda_graph", raising=False)

    assert not hasattr(fire.cuda, "cuda_graph")
    assert engine._can_use_cuda_graph("cuda:0", fire.float16) is True
    assert engine._can_use_cuda_graph("cuda:0", fire.bfloat16) is True

    monkeypatch.setattr(engine, "_can_use_cuda_graph", lambda _dev, _dt: True)
    prompt = [0, 1, 2, 3, 4]
    ref = list(model.generate(prompt, max_tokens=5, temperature=0.0))
    got = [col[0] for col, _ in engine.generate(prompt, num_samples=1, max_tokens=5, temperature=0.0)]
    assert got == ref
    assert events == ["sync", "new", "capture_begin", "capture_end", "replay", "replay", "replay"]
    ws = next(iter(engine._decode_workspaces.values()))
    assert ws.captured is True and ws.in_use is False

    monkeypatch.delattr(fire.cuda, "graph", raising=False)
    assert Engine._can_use_cuda_graph(engine, "cuda:0", fire.float16) is False


def test_engine_forward_last_logits_detaches_legacy_prefill_buffer():
    """Models without last_logits_only must return a detached (B, V) tensor rather than pinning (B, T, V)."""
    class LegacyModel(MockModel):
        def __init__(self, vocab_size=32):
            super().__init__(vocab_size=vocab_size)
            self.last_full_logits = None

        def forward(self, ids, kv_cache=None):
            B, T = ids.shape
            if kv_cache is not None:
                kv_cache.advance(T)
            full = fire.arange(B * T * self.vocab_size, dtype=fire.float32).reshape(B, T, self.vocab_size)
            self.last_full_logits = full
            return full

    model = LegacyModel(vocab_size=32)
    engine = Engine(model, ByteTokenizer())
    assert engine._supports_last_logits_only is False

    ids_prefill = fire.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=fire.long)
    out = engine._forward_last_logits(ids_prefill, kv_cache=None)
    assert tuple(out.shape) == (2, 32)
    assert (out - model.last_full_logits[:, -1, :]).abs().reshape(-1).max().item() == 0.0
    assert out.storage_id != model.last_full_logits.storage_id

    ids_decode = fire.tensor([[1], [6]], dtype=fire.long)
    out_decode = engine._forward_last_logits(ids_decode, kv_cache=None)
    assert tuple(out_decode.shape) == (2, 32)
    assert (out_decode - model.last_full_logits[:, -1, :]).abs().reshape(-1).max().item() == 0.0

