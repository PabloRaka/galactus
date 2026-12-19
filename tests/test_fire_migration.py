"""
Deterministic regression guards verifying the PyTorch -> Fire (fire-ml) migration.

Run: python -m pytest tests/test_fire_migration.py -v
"""

import ast
import math
import sys
from dataclasses import asdict
from pathlib import Path

import fire

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKED_DIRS = ("nanochat", "scripts", "tasks", "tests")


def _tiny_gpt_config():
    from nanochat.gpt import GPTConfig

    return GPTConfig(
        sequence_len=32,
        vocab_size=64,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=32,
        window_pattern="SL",
    )


def _build_tiny_gpt(seed=42):
    from nanochat.gpt import GPT

    fire.manual_seed(seed)
    cfg = _tiny_gpt_config()
    model = GPT(cfg, device="cpu")
    model.init_weights()
    return cfg, model


def _sample_tokens(vocab_size, batch_size=2, seq_len=16, seed=123):
    gen = fire.Generator().manual_seed(seed)
    idx = fire.randint(0, vocab_size, (batch_size, seq_len), dtype=fire.long, generator=gen, device="cpu")
    targets = fire.randint(0, vocab_size, (batch_size, seq_len), dtype=fire.long, generator=gen, device="cpu")
    return idx, targets


class _MinimalTokenizer:
    """Minimal byte-free mock tokenizer sized for the tiny 64-token test vocab."""

    def __init__(self):
        self._special = {
            "<|python_start|>": 58,
            "<|python_end|>": 59,
            "<|output_start|>": 60,
            "<|output_end|>": 61,
            "<|assistant_end|>": 62,
            "<|bos|>": 63,
        }

    def encode_special(self, token_str):
        return self._special[token_str]

    def get_bos_token_id(self):
        return self._special["<|bos|>"]

    def encode(self, text):
        return [b % 58 for b in text.encode("utf-8")]

    def decode(self, tokens):
        return "".join(chr(32 + (t % 58)) for t in tokens if t < 58)


def test_zero_torch_imports_in_repo():
    """Ensure no Python file in the repository imports torch and torch is not loaded."""
    violations = []
    scanned = 0
    for subdir in CHECKED_DIRS:
        root = REPO_ROOT / subdir
        assert root.is_dir(), f"Expected directory missing: {root}"
        for path in sorted(root.rglob("*.py")):
            scanned += 1
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = path.relative_to(REPO_ROOT)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "torch" or alias.name.startswith("torch."):
                            violations.append(f"{rel}:{node.lineno} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "torch" or mod.startswith("torch."):
                        violations.append(f"{rel}:{node.lineno} imports from {mod}")

    assert scanned > 0, "No Python files scanned"
    assert not violations, "Forbidden torch imports found:\n" + "\n".join(violations)
    assert "torch" not in sys.modules, "torch must not be loaded in sys.modules"


def test_gpt_meta_and_device_training_step():
    """Verify meta-device parameter counting and an end-to-end CPU training step."""
    from nanochat.gpt import GPT
    from nanochat.optim import MuonAdamW

    cfg = _tiny_gpt_config()
    meta_model = GPT(cfg, device="meta")
    counts = meta_model.num_scaling_params()
    assert counts["total"] > 0

    fire.manual_seed(42)
    model = GPT(cfg, device="cpu")
    model.init_weights()
    opt = model.setup_optimizer()
    assert isinstance(opt, MuonAdamW)

    idx, targets = _sample_tokens(cfg.vocab_size)
    before = [p.detach().clone() for p in model.parameters()]

    opt.zero_grad()
    loss = model(idx, targets)
    assert fire.isfinite(loss).all()
    assert loss.item() > 0.0

    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert fire.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    opt.step()
    model.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in model.parameters())
    changed = 0
    for prev, curr in zip(before, model.parameters()):
        assert fire.isfinite(curr).all()
        if not fire.equal(prev, curr.detach()):
            changed += 1
    assert changed > 0, "Optimizer step did not update any parameters"


def test_grad_scaler_with_muon_adamw():
    """Verify fire.amp.GradScaler finite update and inf-gradient backoff with MuonAdamW."""
    cfg, model = _build_tiny_gpt(seed=7)
    opt = model.setup_optimizer()
    scaler = fire.amp.GradScaler(device="cpu", init_scale=128.0, enabled=True)
    assert scaler.get_scale() == 128.0

    idx, targets = _sample_tokens(cfg.vocab_size, seed=19)

    # Finite step should unscale, update parameters, and preserve the initial scale.
    before_finite = [p.detach().clone() for p in model.parameters()]
    opt.zero_grad()
    loss = model(idx, targets)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    stepped = scaler.step(opt)
    scaler.update()

    assert stepped is True
    assert scaler.get_scale() == 128.0
    assert any(not fire.equal(a, b.detach()) for a, b in zip(before_finite, model.parameters()))
    assert all(fire.isfinite(p).all() for p in model.parameters())

    # Injected inf gradient must skip the optimizer update and back off scale 128.0 -> 64.0.
    before_inf = [p.detach().clone() for p in model.parameters()]
    opt.zero_grad()
    loss = model(idx, targets)
    scaler.scale(loss).backward()
    model.lm_head.weight.grad = fire.full(
        model.lm_head.weight.shape,
        float("inf"),
        dtype=model.lm_head.weight.dtype,
        device=model.lm_head.weight.device,
    )
    scaler.unscale_(opt)
    stepped_inf = scaler.step(opt)
    scaler.update()

    assert stepped_inf is False
    assert scaler.get_scale() == 64.0
    for prev, curr in zip(before_inf, model.parameters()):
        assert fire.equal(prev, curr.detach()), "Parameter changed despite inf gradient"


def test_checkpoint_and_optimizer_roundtrip(tmp_path):
    """Verify save_checkpoint / load_checkpoint round-trip preserves exact weights, optim state, and logits."""
    from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint
    from nanochat.gpt import GPT

    cfg, orig_model = _build_tiny_gpt(seed=11)
    opt = orig_model.setup_optimizer()
    idx, targets = _sample_tokens(cfg.vocab_size, seed=29)

    # Take one step so both AdamW and Muon optimizer state buffers are populated.
    opt.zero_grad()
    loss = orig_model(idx, targets)
    loss.backward()
    opt.step()

    orig_model.eval()
    with fire.no_grad():
        orig_logits = orig_model(idx)

    meta = {"step": 1, "model_config": asdict(cfg)}
    save_checkpoint(
        str(tmp_path),
        step=1,
        model_data=orig_model.state_dict(),
        optimizer_data=opt.state_dict(),
        meta_data=meta,
    )

    model_data, optimizer_data, loaded_meta = load_checkpoint(
        str(tmp_path), step=1, device="cpu", load_optimizer=True
    )
    assert loaded_meta == meta
    assert optimizer_data is not None and len(optimizer_data["state"]) > 0

    reloaded_model = GPT(cfg, device="cpu")
    reloaded_model.init_weights()
    reloaded_model.load_state_dict(model_data, strict=True)

    reloaded_opt = reloaded_model.setup_optimizer()
    reloaded_opt.load_state_dict(optimizer_data)
    assert len(reloaded_opt.state) == len(opt.state)

    orig_sd = orig_model.state_dict()
    reloaded_sd = reloaded_model.state_dict()
    assert orig_sd.keys() == reloaded_sd.keys()
    for key in orig_sd:
        assert fire.equal(orig_sd[key], reloaded_sd[key]), f"Weight mismatch for {key}"

    reloaded_model.eval()
    with fire.no_grad():
        reloaded_logits = reloaded_model(idx)
    assert fire.equal(orig_logits, reloaded_logits)


def test_fp8_linear_forward_backward():
    """Verify Float8Linear.from_float and convert_to_float8_training forward/backward on (16, 16)."""
    from nanochat.fp8 import Float8Linear, Float8LinearConfig, convert_to_float8_training

    class LinearHolder(fire.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = fire.nn.Linear(16, 16, bias=False)

        def forward(self, x):
            return self.proj(x)

    direct_src = fire.nn.Linear(16, 16, bias=False)
    direct_fp8 = Float8Linear.from_float(direct_src)
    assert isinstance(direct_fp8, Float8Linear)
    assert direct_fp8.weight is direct_src.weight

    holder = LinearHolder()
    orig_weight = holder.proj.weight
    convert_to_float8_training(holder, config=Float8LinearConfig.from_recipe_name("tensorwise"))
    assert isinstance(holder.proj, Float8Linear)
    assert holder.proj.weight is orig_weight

    x = fire.randn(16, 16, generator=fire.Generator().manual_seed(5), requires_grad=True)
    y = holder(x)
    assert y.shape == (16, 16)
    assert fire.isfinite(y).all()

    loss = y.pow(2).mean()
    loss.backward()
    assert x.grad is not None and fire.isfinite(x.grad).all()
    assert holder.proj.weight.grad is not None and fire.isfinite(holder.proj.weight.grad).all()

    # Mixed precision (bf16 activation + fp32 master weight) must preserve exact input/weight grad dtypes.
    from nanochat.fp8 import _Float8Matmul
    x_bf16 = fire.randn(16, 16, generator=fire.Generator().manual_seed(6), dtype=fire.bfloat16, requires_grad=True)
    w_f32 = fire.nn.Parameter(fire.randn(16, 16, generator=fire.Generator().manual_seed(7), dtype=fire.float32))
    y_mp = _Float8Matmul.apply(x_bf16, w_f32)
    assert y_mp.dtype == fire.bfloat16 and fire.isfinite(y_mp).all()
    y_mp.float().pow(2).mean().backward()
    assert x_bf16.grad is not None and x_bf16.grad.dtype == fire.bfloat16 and fire.isfinite(x_bf16.grad).all()
    assert w_f32.grad is not None and w_f32.grad.dtype == fire.float32 and fire.isfinite(w_f32.grad).all()

    # GPT.num_matmul_params must stay unchanged after converting Linear layers to Float8Linear.
    _, gpt_model = _build_tiny_gpt(seed=19)
    before_matmul = gpt_model.num_matmul_params()
    convert_to_float8_training(
        gpt_model,
        config=Float8LinearConfig.from_recipe_name("tensorwise"),
        module_filter_fn=lambda m, _fqn: isinstance(m, fire.nn.Linear) and m.in_features % 16 == 0 and m.out_features % 16 == 0,
    )
    assert any(isinstance(m, Float8Linear) for m in gpt_model.modules())
    assert gpt_model.num_matmul_params() == before_matmul


def test_ddp_scaler_sync_asymmetric_overflow(monkeypatch):
    """Asymmetric overflow across DDP ranks must keep GradScaler scale and growth tracker synchronized."""
    import nanochat.common as common_mod

    p0 = fire.nn.Parameter(fire.tensor([2.0, 3.0], dtype=fire.float32))
    p1 = fire.nn.Parameter(fire.tensor([2.0, 3.0], dtype=fire.float32))
    opt0 = fire.optim.AdamW([p0], lr=0.1)
    opt1 = fire.optim.AdamW([p1], lr=0.1)
    sc0 = fire.amp.GradScaler(device="cpu", init_scale=128.0, backoff_factor=0.5, enabled=True)
    sc1 = fire.amp.GradScaler(device="cpu", init_scale=128.0, backoff_factor=0.5, enabled=True)

    # Rank 0 has finite gradients; rank 1 has inf gradient; MAX all-reduce across both yields 1.
    sc0.scale((p0 * p0).sum()).backward()
    sc1.scale((p1 * p1).sum()).backward()
    p1.grad.fill_(float("inf"))

    monkeypatch.setattr(common_mod.dist, "all_reduce", lambda t, op=None: t.fill_(1))
    before0 = p0.detach().clone()
    before1 = p1.detach().clone()
    common_mod.step_with_scaler(sc0, opt0, "cpu", ddp_sync=True)
    common_mod.step_with_scaler(sc1, opt1, "cpu", ddp_sync=True)

    assert fire.equal(p0.detach(), before0)
    assert fire.equal(p1.detach(), before1)
    assert sc0.state_dict() == sc1.state_dict()
    assert sc0.get_scale() == 64.0
    assert sc0.state_dict()["_growth_tracker"] == 0


def test_eval_bpb_core_and_engine_kvcache():
    """Verify evaluate_bpb, core_eval.forward_model, and Engine.generate_batch with KV cache."""
    from nanochat.core_eval import forward_model
    from nanochat.engine import Engine
    from nanochat.loss_eval import evaluate_bpb

    cfg, model = _build_tiny_gpt(seed=17)
    model.eval()

    # 1. evaluate_bpb over synthetic batches (tokens 0..57 count as 1 byte; 58..63 are special)
    token_bytes = fire.ones(cfg.vocab_size, dtype=fire.int64, device="cpu")
    token_bytes[58:] = 0
    batches = [
        _sample_tokens(58, batch_size=2, seq_len=8, seed=100),
        _sample_tokens(58, batch_size=2, seq_len=8, seed=101),
    ]
    bpb = evaluate_bpb(model, batches, steps=2, token_bytes=token_bytes)
    assert math.isfinite(bpb) and bpb > 0.0

    # 2. core_eval.forward_model
    input_ids, _ = _sample_tokens(cfg.vocab_size, batch_size=2, seq_len=8, seed=102)
    losses, predictions = forward_model(model, input_ids)
    assert losses.shape == input_ids.shape
    assert predictions.shape == input_ids.shape
    assert fire.isfinite(losses[:, :-1]).all()
    assert fire.isnan(losses[:, -1]).all()
    assert (predictions >= 0).all() and (predictions < cfg.vocab_size).all()

    # 3. Engine.generate_batch (prefill + multi-sample decode with KV cache)
    tokenizer = _MinimalTokenizer()
    engine = Engine(model, tokenizer)
    prompt = [tokenizer.get_bos_token_id(), 1, 2, 3, 4]
    max_tokens = 4
    num_samples = 3

    results, masks = engine.generate_batch(
        prompt,
        num_samples=num_samples,
        max_tokens=max_tokens,
        temperature=0.8,
        top_k=16,
        seed=42,
    )
    assert len(results) == num_samples
    assert len(masks) == num_samples
    for seq, mask in zip(results, masks):
        assert seq[:len(prompt)] == prompt
        assert len(prompt) <= len(seq) <= len(prompt) + max_tokens
        assert len(mask) == len(seq)
        assert mask[:len(prompt)] == [0] * len(prompt)
        assert all(isinstance(tok, int) and 0 <= tok < cfg.vocab_size for tok in seq)

    # Greedy KV-cache decoding should be deterministic across samples and calls.
    greedy_a, _ = engine.generate_batch(prompt, num_samples=2, max_tokens=3, temperature=0.0, seed=1)
    greedy_b, _ = engine.generate_batch(prompt, num_samples=2, max_tokens=3, temperature=0.0, seed=99)
    assert greedy_a[0] == greedy_a[1] == greedy_b[0] == greedy_b[1]
