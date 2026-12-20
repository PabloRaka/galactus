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


def test_fp16_scaled_mlp_and_fp32_residual_overflow_guard():
    """Verify FP16 MLP scaled ReLU^2 avoids >65504 overflow and FP16 GPT train+infer works."""
    import os
    import subprocess
    from nanochat.gpt import MLP

    cfg = _tiny_gpt_config()
    mlp = MLP(cfg, device="cpu")
    with fire.no_grad():
        mlp.c_fc.weight.fill_(1.0)
        mlp.c_proj.weight.fill_(0.01)

    # Input scaled so c_fc(x) == 320.0 > sqrt(65504): naive fp16 relu(h)^2 overflows to inf,
    # while scaled (relu(h)*0.5)^2 = 25600 and c_proj(x) = 32768 stays finite, and .float()*4 = 131072 > 65504 stays finite.
    x_large = fire.full((2, 4, cfg.n_embd), 10.0, dtype=fire.float16)
    h_large = mlp.c_fc(x_large)
    assert not bool(fire.isfinite(fire.nn.functional.relu(h_large).square()).all().item())
    y_large = mlp(x_large)
    assert y_large.dtype == fire.float32
    assert bool(fire.isfinite(y_large).all().item())

    # Normal magnitudes must match fp32 reference within fp16 tolerance.
    gen = fire.Generator().manual_seed(123)
    with fire.no_grad():
        mlp.c_fc.weight.copy_(fire.randn(mlp.c_fc.weight.shape, generator=gen) * 0.1)
        mlp.c_proj.weight.copy_(fire.randn(mlp.c_proj.weight.shape, generator=gen) * 0.1)
    x_norm = fire.randn((2, 4, cfg.n_embd), generator=gen, dtype=fire.float32) * 0.5
    ref = mlp(x_norm)
    got = mlp(x_norm.to(fire.float16))
    assert got.dtype == fire.float32
    fire.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    # Subprocess with NANOCHAT_DTYPE=float16 verifies full GPT train + GradScaler + KV-cache Engine.
    env = os.environ.copy()
    env["NANOCHAT_DTYPE"] = "float16"
    env.setdefault("FIRE_ALLOW_NO_IGPU", "1")
    probe = (
        "import fire\n"
        "from nanochat.common import COMPUTE_DTYPE\n"
        "from nanochat.gpt import GPT, GPTConfig\n"
        "from nanochat.engine import Engine\n"
        "from tests.test_fire_migration import _MinimalTokenizer\n"
        "assert COMPUTE_DTYPE == fire.float16\n"
        "fire.manual_seed(7)\n"
        "cfg = GPTConfig(sequence_len=32, vocab_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=32, window_pattern='SL')\n"
        "model = GPT(cfg, device='cpu')\n"
        "model.init_weights()\n"
        "opt = model.setup_optimizer()\n"
        "scaler = fire.amp.GradScaler(device='cpu', init_scale=128.0, enabled=True)\n"
        "gen = fire.Generator().manual_seed(9)\n"
        "idx = fire.randint(0, 58, (2, 16), dtype=fire.long, generator=gen)\n"
        "tgt = fire.randint(0, 58, (2, 16), dtype=fire.long, generator=gen)\n"
        "loss = model(idx, tgt)\n"
        "assert bool(fire.isfinite(loss).all().item())\n"
        "scaler.scale(loss).backward()\n"
        "scaler.unscale_(opt)\n"
        "assert scaler.step(opt) is True\n"
        "scaler.update()\n"
        "model.zero_grad(set_to_none=True)\n"
        "model.eval()\n"
        "tok = _MinimalTokenizer()\n"
        "eng = Engine(model, tok)\n"
        "seqs, _ = eng.generate_batch([tok.get_bos_token_id(), 1, 2, 3], num_samples=2, max_tokens=4, temperature=0.0)\n"
        "assert len(seqs) == 2 and all(len(s) == 8 for s in seqs)\n"
        "print('FP16_GPT_TRAIN_AND_ENGINE_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, f"FP16 subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "FP16_GPT_TRAIN_AND_ENGINE_OK" in res.stdout


def test_v020_beta2_fused_sdk_and_step_with_scaler_integration():
    """Verify MLP fp32_out, fused FP16 GPT parity vs FP32, and single-GPU step_with_scaler overflow/exception safety."""
    import os
    import subprocess
    from unittest.mock import patch
    from nanochat.common import step_with_scaler

    cfg, model = _build_tiny_gpt(seed=17)
    for block in model.transformer.h:
        assert block.mlp.c_proj.fp32_out is True
        assert block.mlp.c_fc.fp32_out is False

    idx, targets = _sample_tokens(cfg.vocab_size, batch_size=2, seq_len=16, seed=21)
    ref_loss = float(model(idx, targets).item())
    assert math.isfinite(ref_loss)

    # Verify real __slots__ GradScaler deferred binding, DDP reset, and exception safety.
    opt = model.setup_optimizer()
    opt._fire_deferred_param_ids = {id(model.lm_head.weight)}
    scaler = fire.amp.GradScaler(device="cpu", init_scale=128.0, growth_interval=1, enabled=True)
    seen_bound = []
    orig_step = opt.step

    def tracking_step(*args, **kwargs):
        seen_bound.append(getattr(opt, "_fire_scaler", None) is scaler)
        return orig_step(*args, **kwargs)

    opt.step = tracking_step
    for _ in range(2):
        loss_d = model(idx, targets)
        scaler.scale(loss_d).backward()
        step_with_scaler(scaler, opt, fire.device("cpu"), ddp_sync=False)
        model.zero_grad(set_to_none=True)
        assert scaler._deferred_ids == {id(model.lm_head.weight)}
        assert getattr(opt, "_fire_scaler", None) is None
    assert seen_bound == [True, True]

    # Exception inside optimizer.step() must propagate without calling scaler.update() or leaking _fire_scaler.
    snap_state = scaler.state_dict()
    loss_err = model(idx, targets)
    scaler.scale(loss_err).backward()

    def failing_step(*args, **kwargs):
        assert getattr(opt, "_fire_scaler", None) is scaler
        raise RuntimeError("simulated optimizer OOM")

    opt.step = failing_step
    try:
        raised = False
        try:
            step_with_scaler(scaler, opt, fire.device("cpu"), ddp_sync=False)
        except RuntimeError as exc:
            raised = "simulated optimizer OOM" in str(exc)
        assert raised, "Expected RuntimeError to propagate from step_with_scaler"
        assert getattr(opt, "_fire_scaler", None) is None
        assert scaler.state_dict() == snap_state
    finally:
        opt.step = orig_step
        model.zero_grad(set_to_none=True)

    # Switching from deferred to a __slots__ non-deferred optimizer must clear _deferred_ids and not crash.
    class _SlottedOpt:
        __slots__ = ("param_groups",)

        def __init__(self, params):
            self.param_groups = [{"params": params}]

        def step(self):
            return None

    slotted = _SlottedOpt([model.lm_head.weight])
    loss_sl = model(idx, targets)
    scaler.scale(loss_sl).backward()
    step_with_scaler(scaler, slotted, fire.device("cpu"), ddp_sync=False)
    assert scaler._deferred_ids == set()
    model.zero_grad(set_to_none=True)

    # Re-bind deferred IDs, then verify switching to DDP mode clears stale deferred IDs on __slots__ GradScaler.
    loss_re = model(idx, targets)
    scaler.scale(loss_re).backward()
    step_with_scaler(scaler, opt, fire.device("cpu"), ddp_sync=False)
    assert scaler._deferred_ids == {id(model.lm_head.weight)}
    model.zero_grad(set_to_none=True)

    loss_ddp = model(idx, targets)
    scaler.scale(loss_ddp).backward()
    with patch("nanochat.common.dist.all_reduce", side_effect=lambda *_a, **_kw: None):
        step_with_scaler(scaler, opt, fire.device("cpu"), ddp_sync=True)
    assert scaler._deferred_ids == set()
    assert getattr(opt, "_fire_scaler", None) is None
    model.zero_grad(set_to_none=True)

    env = os.environ.copy()
    env["NANOCHAT_DTYPE"] = "float16"
    env.setdefault("FIRE_ALLOW_NO_IGPU", "1")
    probe = (
        "import fire\n"
        "from nanochat.common import COMPUTE_DTYPE, step_with_scaler\n"
        "from nanochat.gpt import GPT, GPTConfig\n"
        "assert COMPUTE_DTYPE == fire.float16\n"
        "fire.manual_seed(17)\n"
        "cfg = GPTConfig(sequence_len=32, vocab_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=32, window_pattern='SL')\n"
        "model = GPT(cfg, device='cpu')\n"
        "model.init_weights()\n"
        "opt = model.setup_optimizer()\n"
        "scaler = fire.amp.GradScaler(device='cpu', init_scale=128.0, enabled=True)\n"
        "gen = fire.Generator().manual_seed(21)\n"
        "idx = fire.randint(0, cfg.vocab_size, (2, 16), dtype=fire.long, generator=gen, device='cpu')\n"
        "tgt = fire.randint(0, cfg.vocab_size, (2, 16), dtype=fire.long, generator=gen, device='cpu')\n"
        "loss = model(idx, tgt)\n"
        "loss_val = float(loss.item())\n"
        f"assert abs(loss_val - {ref_loss!r}) < 5e-2, f'FP16 vs FP32 loss mismatch: {{loss_val}} vs {ref_loss!r}'\n"
        "before_w = model.transformer.h[0].mlp.c_proj.weight.detach().clone()\n"
        "scaler.scale(loss).backward()\n"
        "step_with_scaler(scaler, opt, fire.device('cpu'), ddp_sync=False)\n"
        "after_w = model.transformer.h[0].mlp.c_proj.weight.detach().clone()\n"
        "assert float((after_w - before_w).abs().reshape(-1).max().item()) > 0.0\n"
        "assert getattr(opt, '_fire_scaler', None) is None\n"
        "model.zero_grad(set_to_none=True)\n"
        "# Inject Inf overflow and verify step_with_scaler skips update and halves scale.\n"
        "scale_before = scaler.get_scale()\n"
        "w_snap = model.transformer.h[0].mlp.c_proj.weight.detach().clone()\n"
        "loss2 = model(idx, tgt)\n"
        "scaler.scale(loss2).backward()\n"
        "with fire.no_grad():\n"
        "    model.x0_lambdas.grad.fill_(float('inf'))\n"
        "step_with_scaler(scaler, opt, fire.device('cpu'), ddp_sync=False)\n"
        "assert scaler.get_scale() == scale_before * 0.5\n"
        "assert float((model.transformer.h[0].mlp.c_proj.weight.detach() - w_snap).abs().reshape(-1).max().item()) == 0.0\n"
        "assert getattr(opt, '_fire_scaler', None) is None\n"
        "print('BETA2_GALACTUS_FUSED_AND_SCALER_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, f"Beta2 galactus probe failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "BETA2_GALACTUS_FUSED_AND_SCALER_OK" in res.stdout


def test_chat_sft_short_seq_len_buffer_no_deadlock_and_batch_lr_scale(tmp_path):
    """Regression guard: chat_sft must truncate to row_capacity, skip unsupervised truncated rows, and scale LRs by sqrt(B/B_REF)."""
    import os
    import re
    import subprocess

    # 1. Verify GPT.setup_optimizer scales smear_params proportionally with scalar_lr (preserving 0.2 at scalar_lr=0.5).
    _, model_default = _build_tiny_gpt(seed=31)
    opt_default = model_default.setup_optimizer(scalar_lr=0.5)
    smear_lr_default = next(g["lr"] for g in opt_default.param_groups if len(g["params"]) == 3)
    assert math.isclose(smear_lr_default, 0.2, rel_tol=1e-9)

    opt_scaled = model_default.setup_optimizer(scalar_lr=0.05)
    smear_lr_scaled = next(g["lr"] for g in opt_scaled.param_groups if len(g["params"]) == 3)
    assert math.isclose(smear_lr_scaled, 0.02, rel_tol=1e-9)

    # 2. End-to-end scripts.chat_sft run with max_seq_len=32, total_batch_size=64, and mostly >200-token conversations
    # (including user prompts >33 tokens that yield zero assistant tokens after truncation).
    probe = f"""
import math, os, runpy, sys
import fire
import nanochat.checkpoint_manager as ckpt_mod
import nanochat.tokenizer as tok_mod
import tasks.smoltalk as smol_mod
import tasks.mmlu as mmlu_mod
import tasks.gsm8k as gsm_mod
from nanochat.gpt import GPT, GPTConfig
from nanochat.checkpoint_manager import save_checkpoint

class _FakeTok:
    def get_vocab_size(self):
        return 64
    def get_bos_token_id(self):
        return 63
    def render_conversation(self, conv, max_tokens=2048):
        kind = conv["kind"]
        if kind == "long_prompt_no_assistant":
            ids = [63] + [1] * 60 + [2] * 140
            mask = [0] + [0] * 60 + [1] * 140
        elif kind == "long_truncated_with_assistant":
            ids = [63] + [3] * 10 + [4] * 190
            mask = [0] + [0] * 10 + [1] * 190
        else:
            ids = [63] + [5] * 6 + [6] * 8
            mask = [0] + [0] * 6 + [1] * 8
        return ids[:max_tokens], mask[:max_tokens]

class _FakeTask:
    def __init__(self, *args, **kwargs):
        self.rows = []
        for i in range(180):
            if i % 10 < 4:
                self.rows.append({{"kind": "long_prompt_no_assistant"}})
            elif i % 10 < 8:
                self.rows.append({{"kind": "long_truncated_with_assistant"}})
            else:
                self.rows.append({{"kind": "short"}})
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        return self.rows[idx]

fake_tok = _FakeTok()
tok_mod.get_tokenizer = lambda: fake_tok
ckpt_mod.get_tokenizer = lambda: fake_tok
tok_mod.get_token_bytes = lambda device="cpu": fire.ones(64, dtype=fire.int64, device=device)
smol_mod.SmolTalk = _FakeTask
mmlu_mod.MMLU = _FakeTask
gsm_mod.GSM8K = _FakeTask

base_dir = {str(tmp_path)!r}
os.environ["NANOCHAT_BASE_DIR"] = base_dir
cfg = GPTConfig(sequence_len=32, vocab_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=32, window_pattern="SL")
model = GPT(cfg, device="cpu")
model.init_weights()
opt = model.setup_optimizer(unembedding_lr=0.008 * (64 / 524288)**0.5, embedding_lr=0.3 * (64 / 524288)**0.5, matrix_lr=0.02 * (64 / 524288)**0.5, scalar_lr=0.5 * (64 / 524288)**0.5)
save_checkpoint(
    os.path.join(base_dir, "base_checkpoints", "sft_guard"),
    1,
    model.state_dict(),
    opt.state_dict(),
    {{
        "step": 1,
        "val_bpb": 3.0,
        "model_config": {{
            "sequence_len": 32, "vocab_size": 64, "n_layer": 2,
            "n_head": 2, "n_kv_head": 2, "n_embd": 32, "window_pattern": "SL",
        }},
        "user_config": {{
            "embedding_lr": 0.3, "unembedding_lr": 0.008, "matrix_lr": 0.02, "scalar_lr": 0.5,
        }},
        "device_batch_size": 2, "max_seq_len": 32, "total_batch_size": 64,
    }},
    rank=0,
)

sys.argv = [
    "scripts.chat_sft",
    "--device-type=cpu",
    "--model-tag=sft_guard",
    "--load-optimizer=1",
    "--max-seq-len=32",
    "--device-batch-size=2",
    "--total-batch-size=64",
    "--num-iterations=16",
    "--eval-every=16",
    "--eval-tokens=64",
    "--chatcore-every=-1",
    "--mmlu-epochs=1",
    "--gsm8k-epochs=1",
]
runpy.run_module("scripts.chat_sft", run_name="__main__")
"""
    env = os.environ.copy()
    env["NANOCHAT_DTYPE"] = "float32"
    env.setdefault("FIRE_ALLOW_NO_IGPU", "1")
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, f"chat_sft guard failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "Scaling LRs by 0.0110 for batch size 64" in res.stdout
    assert "Loaded optimizer state from pretrained checkpoint" in res.stdout
    losses = [float(m.group(1)) for m in re.finditer(r"step \d+ .*?\| loss: ([^\s|]+)", res.stdout)]
    assert len(losses) == 15, f"Expected 15 step losses (num_iterations=16 with 1 prefetch), got {len(losses)}:\n{res.stdout}"
    assert all(math.isfinite(v) for v in losses), f"Found non-finite SFT loss: {losses}"
    bpb_vals = [float(m.group(1)) for m in re.finditer(r"Validation bpb: ([^\s]+)", res.stdout)]
    assert bpb_vals and all(math.isfinite(v) for v in bpb_vals), f"Non-finite SFT val bpb: {bpb_vals}"


def test_flash_attn_sliding_window_matches_explicit_mask(monkeypatch):
    """Verify native sliding-window SDPA matches explicit causal window mask in forward and backward (MHA and GQA)."""
    import fire.nn.functional as F
    from nanochat.flash_attention import flash_attn

    B, T, D = 2, 16, 16
    orig_sdpa = F.scaled_dot_product_attention
    row = fire.arange(T).unsqueeze(1)
    col = fire.arange(T).unsqueeze(0)

    for Hq, Hkv in ((2, 2), (4, 2)):
        enable_gqa = Hq != Hkv
        for w in (0, 3, 7):
            gen = fire.Generator().manual_seed(100 + Hq * 10 + w)
            q = fire.randn((B, T, Hq, D), generator=gen, requires_grad=True)
            k = fire.randn((B, T, Hkv, D), generator=gen, requires_grad=True)
            v = fire.randn((B, T, Hkv, D), generator=gen, requires_grad=True)
            q_ref = q.detach().clone().requires_grad_(True)
            k_ref = k.detach().clone().requires_grad_(True)
            v_ref = v.detach().clone().requires_grad_(True)
            dy = fire.randn((B, T, Hq, D), generator=gen)

            native_calls = []

            def spy_sdpa(*args, **kwargs):
                native_calls.append(kwargs)
                return orig_sdpa(*args, **kwargs)

            monkeypatch.setattr(F, "scaled_dot_product_attention", spy_sdpa)
            try:
                y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(w, 0))
            finally:
                monkeypatch.setattr(F, "scaled_dot_product_attention", orig_sdpa)

            assert len(native_calls) == 1
            assert native_calls[0].get("is_causal") is True
            assert native_calls[0].get("window_size") == w + 1
            assert native_calls[0].get("attn_mask") is None

            mask = (col <= row) & ((row - col) <= w)
            y_ref = orig_sdpa(
                q_ref.transpose(1, 2),
                k_ref.transpose(1, 2),
                v_ref.transpose(1, 2),
                attn_mask=mask,
                enable_gqa=enable_gqa,
            ).transpose(1, 2)

            (y * dy).sum().backward()
            (y_ref * dy).sum().backward()

            for label, got_t, ref_t in (
                ("out", y, y_ref),
                ("dq", q.grad, q_ref.grad),
                ("dk", k.grad, k_ref.grad),
                ("dv", v.grad, v_ref.grad),
            ):
                assert got_t is not None and ref_t is not None, f"Missing tensor for {label}"
                max_diff = float((got_t - ref_t).abs().reshape(-1).max().item())
                assert max_diff < 1e-5, f"Hq={Hq} Hkv={Hkv} w={w} {label} max_abs_diff={max_diff}"


def test_gpt_bf16_fused_block_forward_and_backward(monkeypatch):
    """Verify BF16 fused GPT block forward/backward preserves BF16 residual stream and valid gradients."""
    import fire.nn.functional as F
    import nanochat.gpt as gpt_mod
    from nanochat.gpt import GPT, GPTConfig

    monkeypatch.setattr(gpt_mod, "COMPUTE_DTYPE", fire.bfloat16)

    fire.manual_seed(42)
    cfg = GPTConfig(
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=32,
        sequence_len=16,
        vocab_size=64,
        window_pattern="SL",
    )
    model = GPT(cfg, device="cpu")
    model.init_weights()

    idx, targets = _sample_tokens(cfg.vocab_size, batch_size=2, seq_len=16, seed=77)

    mix_calls = []
    res_calls = []
    if hasattr(F, "mix_rms_norm"):
        orig_mix = F.mix_rms_norm

        def spy_mix(stream, branch, scale_stream, scale_branch, *args, **kwargs):
            mix_calls.append((stream.dtype, kwargs.get("out_dtype")))
            return orig_mix(stream, branch, scale_stream, scale_branch, *args, **kwargs)

        monkeypatch.setattr(F, "mix_rms_norm", spy_mix)
    if hasattr(F, "residual_rms_norm"):
        orig_res = F.residual_rms_norm

        def spy_res(stream, branch, *args, **kwargs):
            res_calls.append((stream.dtype, branch.dtype, kwargs.get("out_dtype")))
            return orig_res(stream, branch, *args, **kwargs)

        monkeypatch.setattr(F, "residual_rms_norm", spy_res)

    loss = model(idx, targets)
    assert fire.isfinite(loss).all(), f"Non-finite BF16 loss: {loss}"
    assert float(loss.item()) > 0.0

    if hasattr(F, "mix_rms_norm"):
        assert mix_calls == [(fire.bfloat16, fire.bfloat16)] * (cfg.n_layer + 1)
    if hasattr(F, "residual_rms_norm"):
        assert res_calls == [(fire.bfloat16, fire.bfloat16, fire.bfloat16)] * cfg.n_layer

    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert fire.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.dtype == param.dtype, f"Grad dtype mismatch for {name}: {param.grad.dtype} != {param.dtype}"

    assert model.transformer.wte.weight.grad.dtype == fire.bfloat16
    assert model.resid_lambdas.grad.dtype == fire.float32
    assert model.x0_lambdas.grad.dtype == fire.float32
    assert model.lm_head.weight.grad.dtype == fire.float32
    for block in model.transformer.h:
        assert block.attn.c_q.weight.grad.dtype == fire.float32
        assert block.mlp.c_fc.weight.grad.dtype == fire.float32
        assert block.mlp.c_proj.weight.grad.dtype == fire.float32


def test_dataloader_numpy_staging_matches_reference(monkeypatch):
    """Verify NumPy batch staging in BOS-bestfit dataloader is bit-identical to reference packing."""
    import nanochat.dataloader as dl_mod

    bos_id = 999
    B, T = 3, 12
    row_capacity = T + 1
    buffer_size = 6
    num_batches = 4

    # Deterministic synthetic document lengths exercising whole fits, exact fits, and shortest-doc cropping.
    doc_lengths = [
        4, 9, 15, 7, 5, 11, 3, 14,
        8, 6, 13, 2, 10, 16, 4, 12,
        7, 7, 18, 5, 9, 3, 11, 6,
        14, 8, 4, 10, 5, 15, 6, 9,
    ]
    synthetic_batches = []
    doc_id = 0
    for batch_idx in range(0, len(doc_lengths), 4):
        chunk = [f"doc_{doc_id + k}" for k in range(len(doc_lengths[batch_idx:batch_idx + 4]))]
        pq_idx = batch_idx // 16
        rg_idx = (batch_idx // 4) % 4
        synthetic_batches.append((chunk, (pq_idx, rg_idx, 1)))
        doc_id += len(chunk)

    doc_tokens_by_name = {}
    for idx, length in enumerate(doc_lengths):
        body_len = length - 1  # prepend=bos_id adds 1 token
        doc_tokens_by_name[f"doc_{idx}"] = [100 + idx * 20 + j for j in range(body_len)]

    class _MockTokenizer:
        def get_bos_token_id(self):
            return bos_id

        def encode(self, doc_batch, prepend=None, num_threads=1):
            out = []
            for name in doc_batch:
                toks = list(doc_tokens_by_name[name])
                if prepend is not None:
                    toks = [prepend] + toks
                out.append(toks)
            return out

    def _fake_document_batches(split, resume_state_dict, tokenizer_batch_size):
        epoch = 1
        while True:
            for chunk, (pq_idx, rg_idx, _) in synthetic_batches:
                yield list(chunk), (pq_idx, rg_idx, epoch)
            epoch += 1

    # Pure-Python reference implementation of BOS-bestfit packing.
    def _reference_pack(n_batches):
        tok = _MockTokenizer()
        stream = _fake_document_batches("train", None, 4)
        buf = []
        pq_idx, rg_idx, epoch = 0, 0, 1
        whole_fits = 0
        crops = 0
        yielded = []
        for _ in range(n_batches):
            rows = []
            for _row_idx in range(B):
                row = []
                while len(row) < row_capacity:
                    while len(buf) < buffer_size:
                        batch_texts, (pq_idx, rg_idx, epoch) = next(stream)
                        buf.extend(tok.encode(batch_texts, prepend=bos_id, num_threads=1))
                    remaining = row_capacity - len(row)
                    best_idx, best_len = -1, 0
                    for i, doc in enumerate(buf):
                        dlen = len(doc)
                        if dlen <= remaining and dlen > best_len:
                            best_idx, best_len = i, dlen
                    if best_idx >= 0:
                        row.extend(buf.pop(best_idx))
                        whole_fits += 1
                    else:
                        shortest_idx = min(range(len(buf)), key=lambda i: len(buf[i]))
                        row.extend(buf.pop(shortest_idx)[:remaining])
                        crops += 1
                assert len(row) == row_capacity
                rows.append(row)
            ref_in = fire.tensor([r[:-1] for r in rows], dtype=fire.long)
            ref_tgt = fire.tensor([r[1:] for r in rows], dtype=fire.long)
            ref_state = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}
            yielded.append((ref_in, ref_tgt, ref_state))
        return yielded, whole_fits, crops

    ref_batches, whole_fits, crops = _reference_pack(num_batches)
    assert whole_fits > 0 and crops > 0, "Test corpus must exercise both best-fit and crop paths"

    monkeypatch.setattr(dl_mod, "_document_batches", _fake_document_batches)
    loader = dl_mod.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        _MockTokenizer(),
        B=B,
        T=T,
        split="train",
        tokenizer_threads=1,
        tokenizer_batch_size=4,
        device="cpu",
        buffer_size=buffer_size,
    )

    for step, (ref_in, ref_tgt, ref_state) in enumerate(ref_batches):
        inputs, targets, state_dict = next(loader)
        assert inputs.dtype == fire.long and targets.dtype == fire.long
        assert tuple(inputs.shape) == (B, T) and tuple(targets.shape) == (B, T)
        assert fire.equal(inputs, ref_in), f"Batch {step} inputs mismatch"
        assert fire.equal(targets, ref_tgt), f"Batch {step} targets mismatch"
        assert state_dict == ref_state, f"Batch {step} state_dict mismatch: {state_dict} != {ref_state}"
        assert all(int(inputs[r, 0].item()) == bos_id for r in range(B))
        assert fire.equal(inputs[:, 1:], targets[:, :-1])


def test_attention_bhtd_prerope_and_sigmoid_gated_add_parity(monkeypatch):
    """Verify BHTD pre-RoPE SDPA + sigmoid_gated_add matches unfused BTHD reference in forward, backward, and KV-cache."""
    import fire.nn.functional as F
    import nanochat.flash_attention as fa_mod
    from nanochat.engine import KVCache
    from nanochat.flash_attention import flash_attn
    from nanochat.gpt import CausalSelfAttention, GPTConfig

    def _fallback_rope_rms_norm(x, cos, sin, weight=None, eps=1e-6, *, scale=1.0, conj=False):
        half = x.shape[3] // 2
        x1, x2 = x[..., :half], x[..., half:]
        if conj:
            r1, r2 = x1 * cos + x2 * sin, x2 * cos - x1 * sin
        else:
            r1, r2 = x1 * cos - x2 * sin, x1 * sin + x2 * cos
        rot = fire.cat([r1, r2], dim=3)
        normed = F.rms_norm(rot, (rot.size(-1),), weight, eps)
        return normed if scale == 1.0 else normed * scale

    def _fallback_sigmoid_gated_add(v, ve, gate_logits, scale=3.0):
        return v + (scale * fire.sigmoid(gate_logits)).unsqueeze(-1) * ve

    base_rope = getattr(F, "rope_rms_norm", _fallback_rope_rms_norm)
    base_sga = getattr(F, "sigmoid_gated_add", _fallback_sigmoid_gated_add)
    orig_bhtd = flash_attn.flash_attn_bhtd
    orig_func = flash_attn.flash_attn_func

    B, T, C = 2, 12, 32
    for n_head, n_kv_head, window_size in ((4, 4, (T, 0)), (4, 2, (5, 0))):
        head_dim = C // n_head
        cfg = GPTConfig(
            sequence_len=16,
            vocab_size=64,
            n_layer=2,
            n_head=n_head,
            n_kv_head=n_kv_head,
            n_embd=C,
            window_pattern="SL",
        )

        # layer_idx=1 on n_layer=2 enables value embeddings (ve_gate) and kv_cache.advance(T).
        fire.manual_seed(100 + n_kv_head * 7)
        attn_fused = CausalSelfAttention(cfg, layer_idx=1, device="cpu")
        attn_ref = CausalSelfAttention(cfg, layer_idx=1, device="cpu")
        with fire.no_grad():
            for p_f, p_r in zip(attn_fused.parameters(), attn_ref.parameters()):
                p_r.copy_(p_f)

        gen = fire.Generator().manual_seed(200 + n_kv_head * 11)
        x_base = fire.randn((B, T, C), generator=gen, dtype=fire.float32) * 0.5
        ve_base = fire.randn((B, T, n_kv_head * head_dim), generator=gen, dtype=fire.float32) * 0.5
        angles = fire.randn((1, T, 1, head_dim // 2), generator=gen, dtype=fire.float32)
        cos, sin = angles.cos(), angles.sin()
        dy = fire.randn((B, T, C), generator=gen, dtype=fire.float32)

        x_fused = x_base.clone().requires_grad_(True)
        ve_fused = ve_base.clone().requires_grad_(True)
        x_ref = x_base.clone().requires_grad_(True)
        ve_ref = ve_base.clone().requires_grad_(True)

        rope_calls = []
        sga_calls = []
        bhtd_calls = []
        func_calls = []

        def spy_rope(x_in, c_in, s_in, *args, **kwargs):
            rope_calls.append((tuple(x_in.shape), tuple(c_in.shape), tuple(s_in.shape), kwargs.get("scale"), kwargs.get("conj")))
            return base_rope(x_in, c_in, s_in, *args, **kwargs)

        def spy_sga(v_in, ve_in, g_in, *args, **kwargs):
            sga_calls.append((tuple(v_in.shape), tuple(ve_in.shape), tuple(g_in.shape), kwargs.get("scale")))
            return base_sga(v_in, ve_in, g_in, *args, **kwargs)

        def spy_bhtd(q_in, k_in, v_in, *args, **kwargs):
            bhtd_calls.append((tuple(q_in.shape), tuple(k_in.shape), tuple(v_in.shape)))
            return orig_bhtd(q_in, k_in, v_in, *args, **kwargs)

        def spy_func(q_in, k_in, v_in, *args, **kwargs):
            func_calls.append((tuple(q_in.shape), tuple(k_in.shape), tuple(v_in.shape)))
            return orig_func(q_in, k_in, v_in, *args, **kwargs)

        # 1. Training forward + backward on fused BHTD pre-RoPE + sigmoid_gated_add path.
        with monkeypatch.context() as mp:
            mp.setattr(fa_mod, "USE_FA3", False)
            mp.setattr(flash_attn, "USE_FA3", False)
            mp.delattr(F, "qk_rope_rms_norm", raising=False)
            mp.setattr(F, "rope_rms_norm", spy_rope, raising=False)
            mp.setattr(F, "sigmoid_gated_add", spy_sga, raising=False)
            mp.setattr(flash_attn, "flash_attn_bhtd", spy_bhtd)
            mp.setattr(flash_attn, "flash_attn_func", spy_func)

            y_fused = attn_fused(x_fused, ve_fused, (cos, sin), window_size, kv_cache=None)
            (y_fused * dy).sum().backward()

        assert len(sga_calls) == 1 and sga_calls[0][3] == 3.0
        assert len(rope_calls) == 2
        assert rope_calls[0] == ((B, n_head, T, head_dim), (1, 1, T, head_dim // 2), (1, 1, T, head_dim // 2), 1.2, True)
        assert rope_calls[1] == ((B, n_kv_head, T, head_dim), (1, 1, T, head_dim // 2), (1, 1, T, head_dim // 2), 1.2, True)
        assert bhtd_calls == [((B, n_head, T, head_dim), (B, n_kv_head, T, head_dim), (B, n_kv_head, T, head_dim))]
        assert func_calls == []

        # 2. Unfused (B, T, H, D) reference forward + backward.
        with monkeypatch.context() as mp:
            mp.delattr(F, "qk_rope_rms_norm", raising=False)
            mp.delattr(F, "rope_rms_norm", raising=False)
            mp.delattr(F, "sigmoid_gated_add", raising=False)
            mp.setattr(flash_attn, "flash_attn_bhtd", spy_bhtd)
            mp.setattr(flash_attn, "flash_attn_func", spy_func)

            y_ref = attn_ref(x_ref, ve_ref, (cos, sin), window_size, kv_cache=None)
            (y_ref * dy).sum().backward()

        assert len(bhtd_calls) == 1
        assert len(func_calls) == 1

        checks = [
            ("out", y_fused, y_ref),
            ("dx", x_fused.grad, x_ref.grad),
            ("dve", ve_fused.grad, ve_ref.grad),
        ]
        for (name, p_f), (_, p_r) in zip(attn_fused.named_parameters(), attn_ref.named_parameters()):
            checks.append((f"grad.{name}", p_f.grad, p_r.grad))
        for label, got_t, ref_t in checks:
            assert got_t is not None and ref_t is not None, f"Missing tensor for {label}"
            max_diff = float((got_t - ref_t).abs().reshape(-1).max().item())
            assert max_diff < 1e-5, f"Hq={n_head} Hkv={n_kv_head} w={window_size} {label} max_abs_diff={max_diff}"

        # 3. KV-cache prefill + single-token decode must stay on (B, T, H, D) layout and match unfused + full-seq outputs.
        cache_fused = KVCache(B, n_kv_head, 16, head_dim, num_layers=2, device="cpu", dtype=fire.float32)
        cache_ref = KVCache(B, n_kv_head, 16, head_dim, num_layers=2, device="cpu", dtype=fire.float32)
        t_pre = 8
        kv_rope_calls = []
        kv_bhtd_calls = []

        def spy_kv_rope(x_in, c_in, s_in, *args, **kwargs):
            kv_rope_calls.append((tuple(x_in.shape), tuple(c_in.shape)))
            return base_rope(x_in, c_in, s_in, *args, **kwargs)

        def spy_kv_bhtd(*args, **kwargs):
            kv_bhtd_calls.append(args)
            return orig_bhtd(*args, **kwargs)

        with fire.no_grad():
            x_pre = x_base[:, :t_pre].contiguous()
            ve_pre = ve_base[:, :t_pre].contiguous()
            cos_pre, sin_pre = cos[:, :t_pre], sin[:, :t_pre]
            dec_steps = [
                (
                    x_base[:, t:t + 1].contiguous(),
                    ve_base[:, t:t + 1].contiguous(),
                    (cos[:, t:t + 1], sin[:, t:t + 1]),
                )
                for t in range(t_pre, t_pre + 2)
            ]

            with monkeypatch.context() as mp:
                mp.setattr(F, "rope_rms_norm", spy_kv_rope, raising=False)
                mp.setattr(F, "sigmoid_gated_add", base_sga, raising=False)
                mp.setattr(flash_attn, "flash_attn_bhtd", spy_kv_bhtd)

                y_pre_f = attn_fused(x_pre, ve_pre, (cos_pre, sin_pre), window_size, kv_cache=cache_fused)
                dec_f = [
                    attn_fused(x_t, ve_t, cs_t, window_size, kv_cache=cache_fused)
                    for x_t, ve_t, cs_t in dec_steps
                ]

            with monkeypatch.context() as mp:
                mp.delattr(F, "rope_rms_norm", raising=False)
                mp.delattr(F, "sigmoid_gated_add", raising=False)

                y_pre_r = attn_ref(x_pre, ve_pre, (cos_pre, sin_pre), window_size, kv_cache=cache_ref)
                dec_r = [
                    attn_ref(x_t, ve_t, cs_t, window_size, kv_cache=cache_ref)
                    for x_t, ve_t, cs_t in dec_steps
                ]

        assert kv_bhtd_calls == [], "KV-cache inference must not take the training BHTD path"
        assert kv_rope_calls[0] == ((B, t_pre, n_head, head_dim), (1, t_pre, 1, head_dim // 2))
        assert kv_rope_calls[1] == ((B, t_pre, n_kv_head, head_dim), (1, t_pre, 1, head_dim // 2))
        assert cache_fused.get_pos() == cache_ref.get_pos() == t_pre + 2

        y_kv_f = fire.cat([y_pre_f] + dec_f, dim=1)
        y_kv_r = fire.cat([y_pre_r] + dec_r, dim=1)
        for label, a, b in (
            ("kv_vs_ref", y_kv_f, y_kv_r),
            ("kv_vs_train", y_kv_f, y_ref.detach()[:, :t_pre + 2]),
            ("k_cache", cache_fused.k_cache[1, :, :t_pre + 2], cache_ref.k_cache[1, :, :t_pre + 2]),
            ("v_cache", cache_fused.v_cache[1, :, :t_pre + 2], cache_ref.v_cache[1, :, :t_pre + 2]),
        ):
            max_diff = float((a - b).abs().reshape(-1).max().item())
            assert max_diff < 1e-5, f"Hq={n_head} Hkv={n_kv_head} w={window_size} {label} max_abs_diff={max_diff}"


def test_qkv_linear_fp32_grad_vs_fp8_fallback_and_muon_groups(monkeypatch):
    """Verify fused QKV dispatch vs Float8Linear fallback, state_dict keys, and individual (768, 768) Muon groups."""
    import fire.nn.functional as F
    import nanochat.gpt as gpt_mod
    from nanochat.fp8 import Float8Linear, Float8LinearConfig, convert_to_float8_training
    from nanochat.gpt import CausalSelfAttention, GPT, GPTConfig

    def _ref_qkv(x_in, wq, wk, wv):
        return (
            F.linear_fp32_grad(x_in, wq, None),
            F.linear_fp32_grad(x_in, wk, None),
            F.linear_fp32_grad(x_in, wv, None),
        )

    base_qkv = getattr(F, "qkv_linear_fp32_grad", _ref_qkv)

    # 1. Standard Linear in BF16 on CUDA dispatches to F.qkv_linear_fp32_grad (MHA and GQA) and matches fallback.
    B, T, C = 2, 8, 32
    for n_head, n_kv_head in ((4, 4), (4, 2)):
        head_dim = C // n_head
        cfg = GPTConfig(sequence_len=16, vocab_size=64, n_layer=2, n_head=n_head, n_kv_head=n_kv_head, n_embd=C, window_pattern="SL")
        fire.manual_seed(300 + n_kv_head)
        attn_fused = CausalSelfAttention(cfg, layer_idx=0, device="cpu")
        attn_ref = CausalSelfAttention(cfg, layer_idx=0, device="cpu")
        with fire.no_grad():
            for p_f, p_r in zip(attn_fused.parameters(), attn_ref.parameters()):
                p_r.copy_(p_f)

        gen = fire.Generator().manual_seed(400 + n_kv_head)
        x_base = (fire.randn((B, T, C), generator=gen, dtype=fire.float32) * 0.5).to(fire.bfloat16)
        angles = fire.randn((1, T, 1, head_dim // 2), generator=gen, dtype=fire.float32)
        cos, sin = angles.cos().to(fire.bfloat16), angles.sin().to(fire.bfloat16)
        dy = fire.randn((B, T, C), generator=gen, dtype=fire.float32).to(fire.bfloat16)

        qkv_calls = []

        def spy_qkv(x_in, wq, wk, wv):
            qkv_calls.append((tuple(x_in.shape), x_in.dtype, tuple(wq.shape), tuple(wk.shape), tuple(wv.shape)))
            return base_qkv(x_in, wq, wk, wv)

        x_f = x_base.clone().requires_grad_(True)
        x_r = x_base.clone().requires_grad_(True)
        with monkeypatch.context() as mp:
            mp.setattr(gpt_mod, "_is_cuda_tensor", lambda _t: True)
            mp.setattr(F, "qkv_linear_fp32_grad", spy_qkv, raising=False)
            y_f = attn_fused(x_f, None, (cos, sin), (T, 0), kv_cache=None)
            (y_f * dy).float().sum().backward()

        assert len(qkv_calls) == 1
        assert qkv_calls[0] == ((B, T, C), fire.bfloat16, (C, C), (n_kv_head * head_dim, C), (n_kv_head * head_dim, C))

        with monkeypatch.context() as mp:
            mp.delattr(F, "qkv_linear_fp32_grad", raising=False)
            y_r = attn_ref(x_r, None, (cos, sin), (T, 0), kv_cache=None)
            (y_r * dy).float().sum().backward()

        assert fire.equal(y_f, y_r)
        assert fire.equal(x_f.grad, x_r.grad)
        for (name, p_f), (_, p_r) in zip(attn_fused.named_parameters(), attn_ref.named_parameters()):
            assert p_f.grad is not None and p_r.grad is not None, f"Missing grad for {name}"
            assert fire.equal(p_f.grad, p_r.grad), f"Grad mismatch for {name}"

        # Non-CUDA CPU tensor must skip F.qkv_linear_fp32_grad even when present.
        qkv_calls.clear()
        with monkeypatch.context() as mp:
            mp.setattr(F, "qkv_linear_fp32_grad", spy_qkv, raising=False)
            _ = attn_fused(x_base.clone(), None, (cos, sin), (T, 0), kv_cache=None)
        assert qkv_calls == []

    # 2. Float8Linear QKV projections must bypass F.qkv_linear_fp32_grad so FP8 training executes.
    cfg_fp8 = GPTConfig(sequence_len=16, vocab_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=32, window_pattern="SL")
    attn_fp8 = CausalSelfAttention(cfg_fp8, layer_idx=0, device="cpu")
    convert_to_float8_training(
        attn_fp8,
        config=Float8LinearConfig.from_recipe_name("tensorwise"),
        module_filter_fn=lambda m, _fqn: isinstance(m, fire.nn.Linear) and m.in_features % 16 == 0 and m.out_features % 16 == 0,
    )
    assert isinstance(attn_fp8.c_q, Float8Linear)
    assert isinstance(attn_fp8.c_k, Float8Linear)
    assert isinstance(attn_fp8.c_v, Float8Linear)

    fp8_qkv_calls = []
    gen = fire.Generator().manual_seed(410)
    x_fp8 = (fire.randn((2, 8, 32), generator=gen, dtype=fire.float32) * 0.5).to(fire.bfloat16).requires_grad_(True)
    angles = fire.randn((1, 8, 1, 8), generator=gen, dtype=fire.float32)
    cos_f, sin_f = angles.cos().to(fire.bfloat16), angles.sin().to(fire.bfloat16)
    with monkeypatch.context() as mp:
        mp.setattr(gpt_mod, "_is_cuda_tensor", lambda _t: True)
        mp.setattr(F, "qkv_linear_fp32_grad", lambda *a, **kw: fp8_qkv_calls.append(a), raising=False)
        mp.setattr(gpt_mod, "COMPUTE_DTYPE", fire.bfloat16)
        import nanochat.fp8 as fp8_mod
        mp.setattr(fp8_mod, "COMPUTE_DTYPE", fire.bfloat16)
        y_fp8 = attn_fp8(x_fp8, None, (cos_f, sin_f), (8, 0), kv_cache=None)
        y_fp8.float().pow(2).mean().backward()
    assert fp8_qkv_calls == [], "Float8Linear QKV must not bypass into F.qkv_linear_fp32_grad"
    assert fire.isfinite(y_fp8).all()
    assert attn_fp8.c_q.weight.grad is not None and fire.isfinite(attn_fp8.c_q.weight.grad).all()

    # 3. Unchanged state_dict keys (separate c_q/c_k/c_v, no backout_one leaked) and individual (768, 768) Muon groups.
    cfg_d12 = GPTConfig(sequence_len=64, vocab_size=128, n_layer=2, n_head=6, n_kv_head=6, n_embd=768, window_pattern="SL")
    model_d12 = GPT(cfg_d12, device="meta")
    sd = model_d12.state_dict()
    assert "backout_one" not in sd and "_one" not in sd and "cos" not in sd and "sin" not in sd
    for i in range(cfg_d12.n_layer):
        for proj in ("c_q", "c_k", "c_v", "c_proj"):
            key = f"transformer.h.{i}.attn.{proj}.weight"
            assert key in sd and tuple(sd[key].shape) == (768, 768)

    opt_d12 = model_d12.setup_optimizer()
    muon_groups = [g for g in opt_d12.param_groups if g["kind"] == "muon"]
    muon_shapes = {tuple(g["params"][0].shape): len(g["params"]) for g in muon_groups}
    assert muon_shapes[(768, 768)] == 4 * cfg_d12.n_layer
    assert (2304, 768) not in muon_shapes


def test_wave2_fused_gpt_ops_parity_and_fallbacks(monkeypatch):
    """Verify qk_rope_rms_norm, embedding_cast, backout mix_rms_norm, and softcap_cross_entropy parity and fallbacks."""
    import fire.nn.functional as F
    import nanochat.flash_attention as fa_mod
    import nanochat.gpt as gpt_mod
    from nanochat.engine import KVCache
    from nanochat.flash_attention import flash_attn
    from nanochat.gpt import GPT, GPTConfig

    def _fallback_rope_rms(x, cos, sin, scale=1.2, conj=True):
        if hasattr(F, "rope_rms_norm"):
            return F.rope_rms_norm(x, cos, sin, scale=scale, conj=conj)
        half = x.shape[3] // 2
        x1, x2 = x[..., :half], x[..., half:]
        r1, r2 = (x1 * cos + x2 * sin, x2 * cos - x1 * sin) if conj else (x1 * cos - x2 * sin, x1 * sin + x2 * cos)
        return F.rms_norm(fire.cat([r1, r2], dim=3), (x.shape[3],)) * scale

    def _ref_qk_rope_rms_norm(q, k, cos, sin, eps=1e-6, *, scale=1.0, conj=False):
        return _fallback_rope_rms(q, cos, sin, scale=scale, conj=conj), _fallback_rope_rms(k, cos, sin, scale=scale, conj=conj)

    def _ref_embedding_cast(indices, weight, out_dtype=None):
        out = F.embedding(weight, indices)
        return out if (out_dtype is None or out.dtype == out_dtype) else out.to(out_dtype)

    orig_bhtd = flash_attn.flash_attn_bhtd
    orig_mix = F.mix_rms_norm
    orig_logit_softcap = F.logit_softcap

    def _ref_softcap_ce(logits, targets, cap=15.0, ignore_index=-100, reduction="mean"):
        capped = orig_logit_softcap(logits, cap)
        return F.cross_entropy(capped, targets, ignore_index=ignore_index, reduction=reduction)

    base_qk_rope = getattr(F, "qk_rope_rms_norm", _ref_qk_rope_rms_norm)
    base_emb_cast = getattr(F, "embedding_cast", _ref_embedding_cast)
    base_softcap_ce = getattr(F, "softcap_cross_entropy", _ref_softcap_ce)

    # Use unpadded vocab_size=64 (skip slice) and padded vocab_size=60 (slice) to verify both paths.
    for vocab_size in (64, 60):
        cfg = GPTConfig(sequence_len=16, vocab_size=vocab_size, n_layer=2, n_head=4, n_kv_head=2, n_embd=32, window_pattern="SL")
        with monkeypatch.context() as mp:
            mp.setattr(gpt_mod, "COMPUTE_DTYPE", fire.bfloat16)
            mp.setattr(fa_mod, "USE_FA3", False)
            mp.setattr(flash_attn, "USE_FA3", False)

            fire.manual_seed(500 + vocab_size)
            model_fused = GPT(cfg, device="cpu")
            model_fused.init_weights()
            assert "backout_one" not in model_fused.state_dict() and "_one" not in model_fused.__dict__
            assert model_fused.backout_one.ndim == 0 and model_fused.backout_one.dtype == fire.float32
            assert float(model_fused.backout_one.item()) == 1.0

            model_ref = GPT(cfg, device="cpu")
            model_ref.init_weights()
            with fire.no_grad():
                for p_f, p_r in zip(model_fused.parameters(), model_ref.parameters()):
                    p_r.copy_(p_f)

            idx, targets = _sample_tokens(vocab_size, batch_size=2, seq_len=12, seed=550 + vocab_size)

            qk_rope_calls = []
            bhtd_calls = []
            emb_cast_calls = []
            mix_calls = []
            softcap_ce_calls = []
            logit_softcap_calls = []

            def spy_qk_rope(q_in, k_in, c_in, s_in, *args, **kwargs):
                qk_rope_calls.append((tuple(q_in.shape), tuple(k_in.shape), tuple(c_in.shape), kwargs.get("scale"), kwargs.get("conj")))
                return base_qk_rope(q_in, k_in, c_in, s_in, *args, **kwargs)

            def spy_bhtd(q_in, k_in, v_in, *args, **kwargs):
                bhtd_calls.append((tuple(q_in.shape), tuple(k_in.shape), tuple(v_in.shape)))
                return orig_bhtd(q_in, k_in, v_in, *args, **kwargs)

            def spy_emb_cast(indices, weight, out_dtype=None):
                emb_cast_calls.append((tuple(indices.shape), tuple(weight.shape), out_dtype))
                return base_emb_cast(indices, weight, out_dtype=out_dtype)

            def spy_mix(stream, branch, sa, sb, *args, **kwargs):
                mix_calls.append((tuple(stream.shape), sa.ndim, sb.ndim, kwargs.get("eps"), kwargs.get("out_dtype")))
                return orig_mix(stream, branch, sa, sb, *args, **kwargs)

            def spy_softcap_ce(logits_in, targets_in, *args, **kwargs):
                softcap_ce_calls.append((tuple(logits_in.shape), tuple(targets_in.shape), kwargs.get("cap"), kwargs.get("ignore_index"), kwargs.get("reduction")))
                return base_softcap_ce(logits_in, targets_in, *args, **kwargs)

            def spy_logit_softcap(logits_in, cap=15.0):
                logit_softcap_calls.append((tuple(logits_in.shape), cap))
                return orig_logit_softcap(logits_in, cap)

            # 1. Fused training forward + backward (reduction='mean').
            with monkeypatch.context() as mp_f:
                mp_f.setattr(gpt_mod, "_is_cuda_tensor", lambda _t: True)
                mp_f.setattr(F, "qk_rope_rms_norm", spy_qk_rope, raising=False)
                mp_f.setattr(flash_attn, "flash_attn_bhtd", spy_bhtd)
                mp_f.setattr(F, "embedding_cast", spy_emb_cast, raising=False)
                mp_f.setattr(F, "mix_rms_norm", spy_mix)
                mp_f.setattr(F, "softcap_cross_entropy", spy_softcap_ce, raising=False)
                mp_f.setattr(F, "logit_softcap", spy_logit_softcap)

                loss_fused = model_fused(idx, targets, loss_reduction="mean")
                loss_fused.backward()

            assert len(qk_rope_calls) == cfg.n_layer
            assert qk_rope_calls[0] == ((2, 12, 4, 8), (2, 12, 2, 8), (1, 12, 1, 4), 1.2, True)
            assert bhtd_calls == [((2, 4, 12, 8), (2, 2, 12, 8), (2, 2, 12, 8))] * cfg.n_layer
            assert len(emb_cast_calls) == 1 + len(model_fused.value_embeds)
            assert all(dt == fire.bfloat16 for _, _, dt in emb_cast_calls)
            assert len(mix_calls) == cfg.n_layer + 1
            assert mix_calls[-1] == ((2, 12, 32), 0, 0, 1e-6, fire.bfloat16)
            assert softcap_ce_calls == [((24, vocab_size), (24,), 15.0, -1, "mean")]
            assert logit_softcap_calls == [], "Fused softcap_cross_entropy training path must skip F.logit_softcap"

            # 2. Unfused fallback forward + backward (reduction='mean').
            with monkeypatch.context() as mp_r:
                mp_r.delattr(F, "qk_rope_rms_norm", raising=False)
                mp_r.delattr(F, "embedding_cast", raising=False)
                mp_r.delattr(F, "mix_rms_norm", raising=False)
                mp_r.delattr(F, "softcap_cross_entropy", raising=False)
                mp_r.setattr(F, "logit_softcap", spy_logit_softcap)

                loss_ref = model_ref(idx, targets, loss_reduction="mean")
                loss_ref.backward()

            assert len(logit_softcap_calls) == 1
            assert abs(float(loss_fused.item()) - float(loss_ref.item())) < 1e-3
            assert model_fused.backout_lambda.grad is not None and model_ref.backout_lambda.grad is not None
            for (name, p_f), (_, p_r) in zip(model_fused.named_parameters(), model_ref.named_parameters()):
                assert p_f.grad is not None and p_r.grad is not None, f"Missing grad for {name}"
                max_diff = float((p_f.grad.float() - p_r.grad.float()).abs().reshape(-1).max().item())
                assert max_diff < 5e-2, f"vocab={vocab_size} grad.{name} max_abs_diff={max_diff}"

            # 3. Fused reduction='none' and inference (targets=None -> uses F.logit_softcap, skips softcap_cross_entropy).
            softcap_ce_calls.clear()
            logit_softcap_calls.clear()
            with fire.no_grad(), monkeypatch.context() as mp_e:
                mp_e.setattr(gpt_mod, "_is_cuda_tensor", lambda _t: True)
                mp_e.setattr(F, "qk_rope_rms_norm", spy_qk_rope, raising=False)
                mp_e.setattr(F, "embedding_cast", spy_emb_cast, raising=False)
                mp_e.setattr(F, "softcap_cross_entropy", spy_softcap_ce, raising=False)
                mp_e.setattr(F, "logit_softcap", spy_logit_softcap)

                loss_none = model_fused(idx, targets, loss_reduction="none")
                logits_inf = model_fused(idx, targets=None)

            assert tuple(loss_none.shape) == (24,)
            assert softcap_ce_calls == [((24, vocab_size), (24,), 15.0, -1, "none")]
            assert tuple(logits_inf.shape) == (2, 12, vocab_size)
            assert logit_softcap_calls == [((2, 12, vocab_size), 15)]

            # 4. KVCache inference must remain untouched (no qk_rope_rms_norm and no flash_attn_bhtd).
            qk_rope_calls.clear()
            bhtd_calls.clear()
            kv = KVCache(2, cfg.n_kv_head, cfg.sequence_len, cfg.n_embd // cfg.n_head, cfg.n_layer, device="cpu", dtype=fire.bfloat16)
            with fire.no_grad(), monkeypatch.context() as mp_kv:
                mp_kv.setattr(F, "qk_rope_rms_norm", spy_qk_rope, raising=False)
                mp_kv.setattr(flash_attn, "flash_attn_bhtd", spy_bhtd)
                out_pre = model_fused(idx[:, :6], kv_cache=kv)
                out_dec = model_fused(idx[:, 6:7], kv_cache=kv)
            assert qk_rope_calls == []
            assert bhtd_calls == []
            assert tuple(out_pre.shape) == (2, 6, vocab_size)
            assert tuple(out_dec.shape) == (2, 1, vocab_size)

    # 5. Regression: backout_one moves cleanly with GPT.to() and skip_init while staying absent from state_dict().
    cfg_mv = GPTConfig(sequence_len=16, vocab_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=32, window_pattern="SL")
    m_skip = fire.nn.utils.skip_init(GPT, cfg_mv, device="cpu")
    assert str(m_skip.backout_one.device) == "cpu"
    assert "backout_one" not in m_skip.state_dict()
    assert any(name == "backout_one" for name, _ in m_skip.named_buffers())
    m_cpu = GPT(cfg_mv, device="cpu")
    m_cpu.to(dtype=fire.bfloat16)
    assert m_cpu.backout_one.dtype == fire.bfloat16
    assert "backout_one" not in m_cpu.state_dict()
    assert "_one" not in m_cpu.__dict__


def test_fp8_module_filter_and_native_fp8_quantize(monkeypatch):
    """Verify base_train fp8_module_filter exclusions, single-sync loop, and native F.fp8_quantize fast path + fallback."""
    import fire.nn as nn
    import fire.nn.functional as F
    import nanochat.fp8 as fp8_mod
    from nanochat.fp8 import Float8Linear, Float8LinearConfig, _Float8Matmul, _to_fp8, convert_to_float8_training
    from nanochat.gpt import GPT, GPTConfig, Linear

    # 1. Extract and execute the real fp8_module_filter from scripts/base_train.py.
    base_train_path = REPO_ROOT / "scripts" / "base_train.py"
    base_train_src = base_train_path.read_text(encoding="utf-8")
    tree = ast.parse(base_train_src, filename=str(base_train_path))
    filter_node = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "fp8_module_filter"
    )
    ns = {"nn": nn}
    exec(compile(ast.Module(body=[filter_node], type_ignores=[]), str(base_train_path), "exec"), ns)
    fp8_module_filter = ns["fp8_module_filter"]

    # Explicit exclusions must reject lm_head, smear_gate, and *.ve_gate even when dims >= 128 and % 16 == 0.
    big_linear = Linear(128, 128, bias=False, device="meta")
    assert fp8_module_filter(big_linear, "lm_head") is False
    assert fp8_module_filter(big_linear, "smear_gate") is False
    assert fp8_module_filter(big_linear, "transformer.h.0.attn.ve_gate") is False
    assert fp8_module_filter(big_linear, "transformer.h.11.attn.ve_gate") is False
    assert fp8_module_filter(big_linear, "transformer.h.0.attn.c_q") is True
    assert fp8_module_filter(Linear(64, 128, bias=False, device="meta"), "transformer.h.0.attn.c_q") is False
    assert fp8_module_filter(Linear(130, 128, bias=False, device="meta"), "transformer.h.0.attn.c_q") is False

    # End-to-end conversion on a 128-wide GPT keeps lm_head, smear_gate, and ve_gate in full precision.
    cfg = GPTConfig(sequence_len=32, vocab_size=128, n_layer=2, n_head=2, n_kv_head=2, n_embd=128, window_pattern="SL")
    model = GPT(cfg, device="meta")
    convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name("tensorwise"), module_filter_fn=fp8_module_filter)
    assert type(model.lm_head) is Linear
    assert type(model.smear_gate) is Linear
    for block in model.transformer.h:
        assert isinstance(block.attn.c_q, Float8Linear)
        assert isinstance(block.attn.c_k, Float8Linear)
        assert isinstance(block.attn.c_v, Float8Linear)
        assert isinstance(block.attn.c_proj, Float8Linear)
        assert isinstance(block.mlp.c_fc, Float8Linear)
        assert isinstance(block.mlp.c_proj, Float8Linear)
        if block.attn.ve_gate is not None:
            assert type(block.attn.ve_gate) is Linear

    # 2. Verify scripts/base_train.py removed redundant per-step double synchronize().
    while_loops = [n for n in tree.body if isinstance(n, ast.While)]
    assert len(while_loops) == 1
    sync_calls_in_loop = [
        n for n in ast.walk(while_loops[0])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "synchronize"
    ]
    assert len(sync_calls_in_loop) == 1, f"Expected 1 conditional synchronize() inside training loop, got {len(sync_calls_in_loop)}"

    # 3. Verify _Float8Matmul native F.fp8_quantize path (2-tuple return, zero _to_col_major) + FireError fallback.
    gen = fire.Generator().manual_seed(601)
    x_base = fire.randn((32, 16), generator=gen, dtype=fire.bfloat16)
    w_base = fire.randn((48, 16), generator=gen, dtype=fire.float32)
    dy = fire.randn((32, 48), generator=gen, dtype=fire.bfloat16)

    # Pure-Fire reference
    x_ref = x_base.clone().requires_grad_(True)
    w_ref = fire.nn.Parameter(w_base.clone())
    with monkeypatch.context() as mp:
        mp.delattr(F, "fp8_quantize", raising=False)
        y_ref = _Float8Matmul.apply(x_ref, w_ref)
        (y_ref * dy).float().sum().backward()

    # Native F.fp8_quantize path (2-tuple return matching Fire R09 contract)
    quant_calls = []
    col_major_calls = []
    scaled_mm_calls = []

    def fake_fp8_quantize(t, fp8_dtype, *, transpose=False):
        quant_calls.append((tuple(t.shape), fp8_dtype, bool(transpose)))
        q, inv = _to_fp8(t, fp8_dtype)
        return (q.t().contiguous(), inv) if transpose else (q, inv)

    orig_to_col_major = fp8_mod._to_col_major
    orig_scaled_mm = fire._scaled_mm

    def spy_to_col_major(t):
        col_major_calls.append(tuple(t.shape))
        return orig_to_col_major(t)

    def spy_scaled_mm(a, b, *args, **kwargs):
        scaled_mm_calls.append((tuple(a.shape), tuple(a.strides), a.dtype, tuple(b.shape), tuple(b.strides), b.dtype, kwargs.get("out_dtype")))
        return orig_scaled_mm(a, b, *args, **kwargs)

    x_nat = x_base.clone().requires_grad_(True)
    w_nat = fire.nn.Parameter(w_base.clone())
    with monkeypatch.context() as mp:
        mp.setattr(fp8_mod, "_use_native_fp8_quantize", lambda _t: True)
        mp.setattr(fp8_mod, "_to_col_major", spy_to_col_major)
        mp.setattr(fire, "_scaled_mm", spy_scaled_mm)
        mp.setattr(F, "fp8_quantize", fake_fp8_quantize, raising=False)
        y_nat = _Float8Matmul.apply(x_nat, w_nat)
        (y_nat * dy).float().sum().backward()

    assert col_major_calls == [], "Native F.fp8_quantize path must not call _to_col_major"
    assert quant_calls == [
        ((32, 16), fire.float8_e4m3fn, False),
        ((48, 16), fire.float8_e4m3fn, False),
        ((32, 16), fire.float8_e4m3fn, True),
        ((48, 16), fire.float8_e4m3fn, True),
        ((32, 48), fire.float8_e5m2, False),
        ((32, 48), fire.float8_e5m2, True),
    ]
    assert len(scaled_mm_calls) == 3
    for a_sh, a_st, a_dt, b_sh, b_st, b_dt, _ in scaled_mm_calls:
        assert a_st == (a_sh[1], 1), f"Expected row-major A stride {(a_sh[1], 1)}, got {a_st}"
        assert b_st == (1, b_sh[0]), f"Expected col-major B stride {(1, b_sh[0])}, got {b_st}"
        assert (a_dt, b_dt) != (fire.float8_e5m2, fire.float8_e5m2)
    assert scaled_mm_calls[0][6] == x_nat.dtype
    assert scaled_mm_calls[1][6] == x_nat.dtype
    assert scaled_mm_calls[2][6] == w_nat.dtype
    assert fire.equal(y_nat, y_ref)
    assert fire.equal(x_nat.grad, x_ref.grad)
    assert fire.equal(w_nat.grad, w_ref.grad)

    # no_grad must skip transpose=True quantizations entirely.
    quant_calls.clear()
    with fire.no_grad(), monkeypatch.context() as mp:
        mp.setattr(fp8_mod, "_use_native_fp8_quantize", lambda _t: True)
        mp.setattr(F, "fp8_quantize", fake_fp8_quantize, raising=False)
        y_ng = _Float8Matmul.apply(x_nat, w_nat)
    assert quant_calls == [
        ((32, 16), fire.float8_e4m3fn, False),
        ((48, 16), fire.float8_e4m3fn, False),
    ]
    assert fire.equal(y_ng, y_ref)

    # FireError(code="BACKEND_UNAVAILABLE") falls back cleanly; non-availability errors must re-raise.
    def failing_fp8_quantize(t, fp8_dtype, *, transpose=False):
        raise fp8_mod._FIRE_ERROR("fp8 quantize unavailable", code="BACKEND_UNAVAILABLE")

    x_fb = x_base.clone().requires_grad_(True)
    w_fb = fire.nn.Parameter(w_base.clone())
    with monkeypatch.context() as mp:
        mp.setattr(fp8_mod, "_use_native_fp8_quantize", lambda _t: True)
        mp.setattr(fp8_mod, "_to_col_major", spy_to_col_major)
        mp.setattr(F, "fp8_quantize", failing_fp8_quantize, raising=False)
        y_fb = _Float8Matmul.apply(x_fb, w_fb)
        (y_fb * dy).float().sum().backward()

    assert len(col_major_calls) == 2
    assert fire.equal(y_fb, y_ref)
    assert fire.equal(x_fb.grad, x_ref.grad)
    assert fire.equal(w_fb.grad, w_ref.grad)

    def oom_fp8_quantize(t, fp8_dtype, *, transpose=False):
        raise fp8_mod._FIRE_ERROR("CUDA OOM", code="OUT_OF_MEMORY")

    raised_oom = False
    with monkeypatch.context() as mp:
        mp.setattr(fp8_mod, "_use_native_fp8_quantize", lambda _t: True)
        mp.setattr(F, "fp8_quantize", oom_fp8_quantize, raising=False)
        try:
            _Float8Matmul.apply(x_base.clone().requires_grad_(True), fire.nn.Parameter(w_base.clone()))
        except fp8_mod._FIRE_ERROR as exc:
            raised_oom = getattr(exc, "code", None) == "OUT_OF_MEMORY"
    assert raised_oom, "Non-BACKEND_UNAVAILABLE FireError must not be swallowed"

    # 4. Float8Linear.from_float preserves fp32_out and outputs fp32 under FP16 compute (no FP16 overflow).
    for block in model.transformer.h:
        assert block.mlp.c_proj.fp32_out is True
        assert block.mlp.c_fc.fp32_out is False
    lin_fp32 = Linear(16, 16, bias=False, device="cpu", fp32_out=True)
    with fire.no_grad():
        lin_fp32.weight.fill_(20.0)
    fp8_fp32 = Float8Linear.from_float(lin_fp32)
    assert fp8_fp32.fp32_out is True
    fp8_mm_out_dtypes = []

    def spy_mm_fp32(a, b, *args, **kwargs):
        fp8_mm_out_dtypes.append(kwargs.get("out_dtype"))
        return orig_scaled_mm(a, b, *args, **kwargs)

    big_in = fire.full((2, 16, 16), 300.0, dtype=fire.float16)
    with monkeypatch.context() as mp:
        mp.setattr(fp8_mod, "COMPUTE_DTYPE", fire.float16)
        mp.delattr(F, "fp8_linear", raising=False)
        mp.setattr(fire, "_scaled_mm", spy_mm_fp32)
        big_out = fp8_fp32(big_in)
    assert fp8_mm_out_dtypes == [fire.float32]
    assert big_out.dtype == fire.float32 and fire.isfinite(big_out).all()

    if hasattr(F, "fp8_linear"):
        orig_fp8_linear = F.fp8_linear
        fp8_lin_out_dtypes = []

        def spy_fp8_linear_fp32(*args, **kwargs):
            fp8_lin_out_dtypes.append(kwargs.get("out_dtype"))
            return orig_fp8_linear(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(fp8_mod, "COMPUTE_DTYPE", fire.float16)
            mp.setattr(F, "fp8_linear", spy_fp8_linear_fp32)
            big_out_nat = fp8_fp32(big_in)
        assert fp8_lin_out_dtypes == [fire.float32]
        assert big_out_nat.dtype == fire.float32 and fire.isfinite(big_out_nat).all()

    # 5. Extract and test disable_fp8(model): normal exit, body exception, and mid-swap failure restore.
    from contextlib import contextmanager
    disable_node = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "disable_fp8"
    )
    dis_ns = {"contextmanager": contextmanager, "Linear": Linear}
    exec(compile(ast.Module(body=[disable_node], type_ignores=[]), str(base_train_path), "exec"), dis_ns)
    disable_fp8 = dis_ns["disable_fp8"]

    orig_fp8 = [
        (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj)
        for block in model.transformer.h
    ]
    with disable_fp8(model):
        for block, saved_tuple in zip(model.transformer.h, orig_fp8):
            cur = (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj)
            for mod_now, mod_orig in zip(cur, saved_tuple):
                assert type(mod_now) is Linear and mod_now.weight is mod_orig.weight
            assert block.mlp.c_proj.fp32_out is True and block.mlp.c_fc.fp32_out is False
    for block, saved_tuple in zip(model.transformer.h, orig_fp8):
        cur = (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj)
        assert all(a is b for a, b in zip(cur, saved_tuple))

    body_raised = False
    try:
        with disable_fp8(model):
            assert type(model.transformer.h[0].attn.c_q) is Linear
            raise RuntimeError("eval boom")
    except RuntimeError:
        body_raised = True
    assert body_raised
    for block, saved_tuple in zip(model.transformer.h, orig_fp8):
        cur = (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj)
        assert all(a is b for a, b in zip(cur, saved_tuple))

    calls_seen = {"n": 0}
    def flaky_linear(*args, **kwargs):
        calls_seen["n"] += 1
        if calls_seen["n"] == 3:
            raise RuntimeError("mid-swap failure")
        return Linear(*args, **kwargs)

    dis_ns["Linear"] = flaky_linear
    swap_raised = False
    try:
        with disable_fp8(model):
            pass
    except RuntimeError:
        swap_raised = True
    finally:
        dis_ns["Linear"] = Linear
    assert swap_raised
    for block, saved_tuple in zip(model.transformer.h, orig_fp8):
        cur = (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj)
        assert all(a is b for a, b in zip(cur, saved_tuple))


def test_gpt_fp8_native_linear_and_qkv_no_python_trampoline(monkeypatch):
    """Verify Float8Linear GPT dispatches to native F.fp8_linear and F.fp8_qkv_linear without _Float8Matmul."""
    from contextlib import contextmanager
    import fire.nn as nn
    import fire.nn.functional as F
    import nanochat.engine as engine_mod
    import nanochat.fp8 as fp8_mod
    import nanochat.gpt as gpt_mod
    from nanochat.engine import Engine
    from nanochat.fp8 import Float8Linear, Float8LinearConfig, _Float8Matmul, convert_to_float8_training
    from nanochat.gpt import GPT, Linear

    assert hasattr(F, "fp8_linear"), "Expected native F.fp8_linear in fire.nn.functional"
    assert hasattr(F, "fp8_qkv_linear"), "Expected native F.fp8_qkv_linear in fire.nn.functional"

    base_train_path = REPO_ROOT / "scripts" / "base_train.py"
    base_train_src = base_train_path.read_text(encoding="utf-8")
    tree = ast.parse(base_train_src, filename=str(base_train_path))
    disable_node = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "disable_fp8"
    )
    dis_ns = {"contextmanager": contextmanager, "Linear": Linear}
    exec(compile(ast.Module(body=[disable_node], type_ignores=[]), str(base_train_path), "exec"), dis_ns)
    disable_fp8 = dis_ns["disable_fp8"]

    with monkeypatch.context() as mp:
        mp.setattr(gpt_mod, "COMPUTE_DTYPE", fire.bfloat16)
        mp.setattr(fp8_mod, "COMPUTE_DTYPE", fire.bfloat16)
        mp.setattr(engine_mod, "COMPUTE_DTYPE", fire.bfloat16)

        fire.manual_seed(42)
        cfg = _tiny_gpt_config()
        model = GPT(cfg, device="cpu")
        model.init_weights()

        pre_sd_keys = set(model.state_dict().keys())
        pre_matmul_params = model.num_matmul_params()

        def tiny_fp8_filter(mod, fqn):
            if not isinstance(mod, nn.Linear):
                return False
            if fqn in ("lm_head", "smear_gate") or fqn.endswith(".ve_gate"):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < cfg.n_embd:
                return False
            return True

        convert_to_float8_training(
            model,
            config=Float8LinearConfig.from_recipe_name("tensorwise"),
            module_filter_fn=tiny_fp8_filter,
        )

        assert type(model.lm_head) is Linear
        assert type(model.smear_gate) is Linear
        for block in model.transformer.h:
            assert isinstance(block.attn.c_q, Float8Linear)
            assert isinstance(block.attn.c_k, Float8Linear)
            assert isinstance(block.attn.c_v, Float8Linear)
            assert isinstance(block.attn.c_proj, Float8Linear)
            assert isinstance(block.mlp.c_fc, Float8Linear)
            assert isinstance(block.mlp.c_proj, Float8Linear)
            if block.attn.ve_gate is not None:
                assert type(block.attn.ve_gate) is Linear

        assert set(model.state_dict().keys()) == pre_sd_keys
        assert model.num_matmul_params() == pre_matmul_params

        orig_fp8_linear = F.fp8_linear
        orig_fp8_qkv_linear = F.fp8_qkv_linear
        fp8_linear_calls = []
        fp8_qkv_calls = []

        def spy_fp8_linear(x, weight, bias=None, *, out_dtype=None):
            fp8_linear_calls.append((tuple(x.shape), x.dtype, tuple(weight.shape), weight.dtype, out_dtype))
            return orig_fp8_linear(x, weight, bias, out_dtype=out_dtype)

        def spy_fp8_qkv_linear(x, w_q, w_k, w_v, bias_q=None, bias_k=None, bias_v=None):
            fp8_qkv_calls.append((tuple(x.shape), x.dtype, tuple(w_q.shape), tuple(w_k.shape), tuple(w_v.shape)))
            return orig_fp8_qkv_linear(x, w_q, w_k, w_v, bias_q, bias_k, bias_v)

        def forbid_python_trampoline(cls, *args, **kwargs):
            raise AssertionError(
                "Python _Float8Matmul trampoline must not be called when F.fp8_linear/F.fp8_qkv_linear exist"
            )

        mp.setattr(_Float8Matmul, "apply", classmethod(forbid_python_trampoline))
        mp.setattr(F, "fp8_linear", spy_fp8_linear)
        mp.setattr(F, "fp8_qkv_linear", spy_fp8_qkv_linear)

        idx, targets = _sample_tokens(cfg.vocab_size, batch_size=2, seq_len=16, seed=71)
        loss = model(idx, targets)
        assert fire.isfinite(loss).all() and float(loss.item()) > 0.0
        loss.backward()

        assert len(fp8_qkv_calls) == cfg.n_layer
        assert len(fp8_linear_calls) == 3 * cfg.n_layer
        for x_sh, x_dt, wq_sh, wk_sh, wv_sh in fp8_qkv_calls:
            assert x_sh == (2, 16, cfg.n_embd) and x_dt == fire.bfloat16
            assert wq_sh == wk_sh == wv_sh == (cfg.n_embd, cfg.n_embd)
        expected_w_shapes = [(cfg.n_embd, cfg.n_embd), (4 * cfg.n_embd, cfg.n_embd), (cfg.n_embd, 4 * cfg.n_embd)] * cfg.n_layer
        assert [c[2] for c in fp8_linear_calls] == expected_w_shapes
        assert all(c[1] == fire.bfloat16 and c[3] == fire.float32 and c[4] is None for c in fp8_linear_calls)

        for name, param in model.named_parameters():
            assert param.grad is not None, f"Missing gradient for {name}"
            assert fire.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
            assert param.grad.dtype == param.dtype, f"Grad dtype mismatch for {name}: {param.grad.dtype} != {param.dtype}"

        assert model.lm_head.weight.grad.dtype == fire.float32
        assert model.smear_gate.weight.grad.dtype == fire.float32
        assert model.resid_lambdas.grad.dtype == fire.float32
        assert model.x0_lambdas.grad.dtype == fire.float32
        for block in model.transformer.h:
            assert block.attn.c_q.weight.grad.dtype == fire.float32
            assert block.attn.c_k.weight.grad.dtype == fire.float32
            assert block.attn.c_v.weight.grad.dtype == fire.float32
            assert block.attn.c_proj.weight.grad.dtype == fire.float32
            assert block.mlp.c_fc.weight.grad.dtype == fire.float32
            assert block.mlp.c_proj.weight.grad.dtype == fire.float32
            if block.attn.ve_gate is not None:
                assert block.attn.ve_gate.weight.grad.dtype == fire.float32

        # Swapping Float8Linear -> Linear via disable_fp8 supports KVCache Engine.generate_batch and restores cleanly.
        orig_fp8_mods = [
            (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj)
            for block in model.transformer.h
        ]
        model.eval()
        fp8_linear_calls.clear()
        fp8_qkv_calls.clear()
        tokenizer = _MinimalTokenizer()
        prompt = [tokenizer.get_bos_token_id(), 1, 2, 3, 4]
        with disable_fp8(model):
            for block, saved_tuple in zip(model.transformer.h, orig_fp8_mods):
                cur = (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj)
                for mod_now, mod_orig in zip(cur, saved_tuple):
                    assert type(mod_now) is Linear and mod_now.weight is mod_orig.weight
            engine = Engine(model, tokenizer)
            results, masks = engine.generate_batch(
                prompt,
                num_samples=2,
                max_tokens=4,
                temperature=0.0,
                seed=7,
            )
        assert fp8_linear_calls == [] and fp8_qkv_calls == []
        assert len(results) == 2 and len(masks) == 2
        assert results[0] == results[1]
        for seq, mask in zip(results, masks):
            assert seq[:len(prompt)] == prompt
            assert len(prompt) <= len(seq) <= len(prompt) + 4
            assert len(mask) == len(seq)
            assert all(isinstance(tok, int) and 0 <= tok < cfg.vocab_size for tok in seq)

        for block, saved_tuple in zip(model.transformer.h, orig_fp8_mods):
            cur = (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj)
            assert all(a is b for a, b in zip(cur, saved_tuple))
        assert set(model.state_dict().keys()) == pre_sd_keys
        assert model.num_matmul_params() == pre_matmul_params


def test_gpt_fp8_gqa_partial_filter_kvcache_and_fire_float8_params(monkeypatch):
    """Verify FP8 GQA QKV dispatch, partial QKV filter bypass, active FP8 KVCache generation, and fire.Float8Linear param counting."""
    import fire.nn as nn
    import fire.nn.functional as F
    import nanochat.engine as engine_mod
    import nanochat.fp8 as fp8_mod
    import nanochat.gpt as gpt_mod
    from nanochat.engine import Engine, KVCache
    from nanochat.fp8 import Float8Linear, Float8LinearConfig, _Float8Matmul, convert_to_float8_training
    from nanochat.gpt import GPT, GPTConfig, Linear

    assert hasattr(F, "fp8_linear"), "Expected native F.fp8_linear in fire.nn.functional"
    assert hasattr(F, "fp8_qkv_linear"), "Expected native F.fp8_qkv_linear in fire.nn.functional"

    cfg_gqa = GPTConfig(
        sequence_len=32,
        vocab_size=64,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=64,
        window_pattern="SL",
    )
    head_dim = cfg_gqa.n_embd // cfg_gqa.n_head
    kv_dim = cfg_gqa.n_kv_head * head_dim

    def gqa_all_fp8_filter(mod, fqn):
        if not isinstance(mod, nn.Linear):
            return False
        if fqn in ("lm_head", "smear_gate") or fqn.endswith(".ve_gate"):
            return False
        return mod.in_features % 16 == 0 and mod.out_features % 16 == 0

    def gqa_partial_fp8_filter(mod, fqn):
        if not gqa_all_fp8_filter(mod, fqn):
            return False
        return min(mod.in_features, mod.out_features) >= cfg_gqa.n_embd

    with monkeypatch.context() as mp:
        mp.setattr(gpt_mod, "COMPUTE_DTYPE", fire.bfloat16)
        mp.setattr(fp8_mod, "COMPUTE_DTYPE", fire.bfloat16)
        mp.setattr(engine_mod, "COMPUTE_DTYPE", fire.bfloat16)

        orig_fp8_linear = F.fp8_linear
        orig_fp8_qkv_linear = F.fp8_qkv_linear
        fp8_linear_calls = []
        fp8_qkv_calls = []

        def spy_fp8_linear(x, weight, bias=None, *, out_dtype=None):
            out = orig_fp8_linear(x, weight, bias, out_dtype=out_dtype)
            fp8_linear_calls.append(
                (tuple(x.shape), x.dtype, tuple(weight.shape), weight.dtype, tuple(out.shape), out_dtype)
            )
            return out

        def spy_fp8_qkv_linear(x, w_q, w_k, w_v, bias_q=None, bias_k=None, bias_v=None):
            q, k, v = orig_fp8_qkv_linear(x, w_q, w_k, w_v, bias_q, bias_k, bias_v)
            fp8_qkv_calls.append(
                (
                    tuple(x.shape),
                    x.dtype,
                    tuple(w_q.shape),
                    tuple(w_k.shape),
                    tuple(w_v.shape),
                    tuple(q.shape),
                    tuple(k.shape),
                    tuple(v.shape),
                )
            )
            return q, k, v

        def forbid_python_trampoline(cls, *args, **kwargs):
            raise AssertionError(
                "Python _Float8Matmul trampoline must not be called when F.fp8_linear/F.fp8_qkv_linear exist"
            )

        mp.setattr(_Float8Matmul, "apply", classmethod(forbid_python_trampoline))
        mp.setattr(F, "fp8_linear", spy_fp8_linear)
        mp.setattr(F, "fp8_qkv_linear", spy_fp8_qkv_linear)

        idx, targets = _sample_tokens(cfg_gqa.vocab_size, batch_size=2, seq_len=16, seed=83)

        # (a) Full GQA FP8 conversion dispatches F.fp8_qkv_linear with exact GQA shapes and finite grads.
        fire.manual_seed(42)
        model_gqa = GPT(cfg_gqa, device="cpu")
        model_gqa.init_weights()
        pre_gqa_matmul_params = model_gqa.num_matmul_params()
        convert_to_float8_training(
            model_gqa,
            config=Float8LinearConfig.from_recipe_name("tensorwise"),
            module_filter_fn=gqa_all_fp8_filter,
        )
        assert model_gqa.num_matmul_params() == pre_gqa_matmul_params
        for block in model_gqa.transformer.h:
            assert isinstance(block.attn.c_q, Float8Linear)
            assert isinstance(block.attn.c_k, Float8Linear)
            assert isinstance(block.attn.c_v, Float8Linear)
            assert isinstance(block.attn.c_proj, Float8Linear)
            assert isinstance(block.mlp.c_fc, Float8Linear)
            assert isinstance(block.mlp.c_proj, Float8Linear)

        loss_gqa = model_gqa(idx, targets)
        assert fire.isfinite(loss_gqa).all() and float(loss_gqa.item()) > 0.0
        loss_gqa.backward()

        assert len(fp8_qkv_calls) == cfg_gqa.n_layer
        assert len(fp8_linear_calls) == 3 * cfg_gqa.n_layer
        for x_sh, x_dt, wq_sh, wk_sh, wv_sh, q_sh, k_sh, v_sh in fp8_qkv_calls:
            assert x_sh == (2, 16, cfg_gqa.n_embd) and x_dt == fire.bfloat16
            assert wq_sh == (cfg_gqa.n_embd, cfg_gqa.n_embd)
            assert wk_sh == (kv_dim, cfg_gqa.n_embd)
            assert wv_sh == (kv_dim, cfg_gqa.n_embd)
            assert q_sh == (2, 16, cfg_gqa.n_embd)
            assert k_sh == (2, 16, kv_dim)
            assert v_sh == (2, 16, kv_dim)
        expected_gqa_linear_w = [
            (cfg_gqa.n_embd, cfg_gqa.n_embd),
            (4 * cfg_gqa.n_embd, cfg_gqa.n_embd),
            (cfg_gqa.n_embd, 4 * cfg_gqa.n_embd),
        ] * cfg_gqa.n_layer
        assert [c[2] for c in fp8_linear_calls] == expected_gqa_linear_w
        for name, param in model_gqa.named_parameters():
            assert param.grad is not None, f"Missing GQA gradient for {name}"
            assert tuple(param.grad.shape) == tuple(param.shape), f"GQA grad shape mismatch for {name}"
            assert fire.isfinite(param.grad).all(), f"Non-finite GQA gradient for {name}"
            assert param.grad.dtype == param.dtype, f"GQA grad dtype mismatch for {name}"
        for block in model_gqa.transformer.h:
            assert tuple(block.attn.c_q.weight.grad.shape) == (cfg_gqa.n_embd, cfg_gqa.n_embd)
            assert tuple(block.attn.c_k.weight.grad.shape) == (kv_dim, cfg_gqa.n_embd)
            assert tuple(block.attn.c_v.weight.grad.shape) == (kv_dim, cfg_gqa.n_embd)

        # (c) Engine.generate_batch with KVCache runs deterministically with Float8Linear active.
        model_gqa.eval()
        fp8_linear_calls.clear()
        fp8_qkv_calls.clear()
        tokenizer = _MinimalTokenizer()
        prompt = [tokenizer.get_bos_token_id(), 1, 2, 3, 4]
        engine = Engine(model_gqa, tokenizer)
        results_a, masks_a = engine.generate_batch(
            prompt,
            num_samples=2,
            max_tokens=4,
            temperature=0.0,
            seed=7,
        )
        run1_qkv_calls = list(fp8_qkv_calls)
        run1_linear_calls = list(fp8_linear_calls)
        assert len(run1_qkv_calls) >= cfg_gqa.n_layer
        assert len(run1_linear_calls) >= 3 * cfg_gqa.n_layer
        assert run1_qkv_calls[0][0] == (1, len(prompt), cfg_gqa.n_embd)

        fp8_linear_calls.clear()
        fp8_qkv_calls.clear()
        results_b, masks_b = engine.generate_batch(
            prompt,
            num_samples=2,
            max_tokens=4,
            temperature=0.0,
            seed=7,
        )
        assert results_a == results_b
        assert masks_a == masks_b
        assert len(results_a) == 2 and len(masks_a) == 2
        assert results_a[0] == results_a[1]
        assert fp8_qkv_calls == run1_qkv_calls
        assert fp8_linear_calls == run1_linear_calls
        for seq, mask in zip(results_a, masks_a):
            assert seq[:len(prompt)] == prompt
            assert len(prompt) <= len(seq) <= len(prompt) + 4
            assert len(mask) == len(seq)
            assert all(isinstance(tok, int) and 0 <= tok < cfg_gqa.vocab_size for tok in seq)

        # Explicit KVCache prefill (T > 1) and decode (T = 1) with Float8Linear active.
        fp8_linear_calls.clear()
        fp8_qkv_calls.clear()
        with fire.inference_mode():
            kv = KVCache(
                2,
                cfg_gqa.n_kv_head,
                cfg_gqa.sequence_len,
                head_dim,
                cfg_gqa.n_layer,
                device="cpu",
                dtype=fire.bfloat16,
            )
            logits_pre = model_gqa(idx[:, :5], kv_cache=kv)
            logits_dec = model_gqa(idx[:, 5:6], kv_cache=kv)
        assert kv.get_pos() == 6
        assert tuple(logits_pre.shape) == (2, 5, cfg_gqa.vocab_size) and fire.isfinite(logits_pre).all()
        assert tuple(logits_dec.shape) == (2, 1, cfg_gqa.vocab_size) and fire.isfinite(logits_dec).all()
        assert [c[0] for c in fp8_qkv_calls] == (
            [(2, 5, cfg_gqa.n_embd)] * cfg_gqa.n_layer + [(2, 1, cfg_gqa.n_embd)] * cfg_gqa.n_layer
        )
        assert len(fp8_linear_calls) == 2 * 3 * cfg_gqa.n_layer

        # (b) Partial GQA filter (c_q -> Float8Linear, c_k/c_v -> Linear) bypasses F.fp8_qkv_linear cleanly.
        fp8_linear_calls.clear()
        fp8_qkv_calls.clear()
        fire.manual_seed(43)
        model_partial = GPT(cfg_gqa, device="cpu")
        model_partial.init_weights()
        convert_to_float8_training(
            model_partial,
            config=Float8LinearConfig.from_recipe_name("tensorwise"),
            module_filter_fn=gqa_partial_fp8_filter,
        )
        for block in model_partial.transformer.h:
            assert isinstance(block.attn.c_q, Float8Linear)
            assert type(block.attn.c_k) is Linear
            assert type(block.attn.c_v) is Linear
            assert isinstance(block.attn.c_proj, Float8Linear)
            assert isinstance(block.mlp.c_fc, Float8Linear)
            assert isinstance(block.mlp.c_proj, Float8Linear)

        loss_partial = model_partial(idx, targets)
        assert fire.isfinite(loss_partial).all() and float(loss_partial.item()) > 0.0
        loss_partial.backward()

        assert fp8_qkv_calls == [], "Partial GQA FP8 filter must bypass F.fp8_qkv_linear"
        assert len(fp8_linear_calls) == 4 * cfg_gqa.n_layer
        expected_partial_linear_w = [
            (cfg_gqa.n_embd, cfg_gqa.n_embd),
            (cfg_gqa.n_embd, cfg_gqa.n_embd),
            (4 * cfg_gqa.n_embd, cfg_gqa.n_embd),
            (cfg_gqa.n_embd, 4 * cfg_gqa.n_embd),
        ] * cfg_gqa.n_layer
        assert [c[2] for c in fp8_linear_calls] == expected_partial_linear_w
        for name, param in model_partial.named_parameters():
            assert param.grad is not None, f"Missing partial-GQA gradient for {name}"
            assert tuple(param.grad.shape) == tuple(param.shape), f"Partial-GQA grad shape mismatch for {name}"
            assert fire.isfinite(param.grad).all(), f"Non-finite partial-GQA gradient for {name}"
            assert param.grad.dtype == param.dtype, f"Partial-GQA grad dtype mismatch for {name}"

        # (d) Converting GPT with fire.convert_to_float8_training (fire.Float8Linear) preserves GPT.num_matmul_params().
        fire.manual_seed(44)
        model_fire_fp8 = GPT(cfg_gqa, device="cpu")
        model_fire_fp8.init_weights()
        pre_fire_matmul_params = model_fire_fp8.num_matmul_params()
        pre_fire_flops = model_fire_fp8.estimate_flops()
        pre_fire_sd_keys = set(model_fire_fp8.state_dict().keys())

        fire.convert_to_float8_training(
            model_fire_fp8,
            config=fire.Float8LinearConfig.from_recipe_name("tensorwise"),
            module_filter_fn=gqa_all_fp8_filter,
        )
        assert type(model_fire_fp8.lm_head) is Linear
        assert type(model_fire_fp8.smear_gate) is Linear
        for block in model_fire_fp8.transformer.h:
            for mod in (
                block.attn.c_q,
                block.attn.c_k,
                block.attn.c_v,
                block.attn.c_proj,
                block.mlp.c_fc,
                block.mlp.c_proj,
            ):
                assert isinstance(mod, fire.Float8Linear)
                assert not isinstance(mod, nn.Linear)
        assert model_fire_fp8.num_matmul_params() == pre_fire_matmul_params
        assert model_fire_fp8.estimate_flops() == pre_fire_flops
        assert set(model_fire_fp8.state_dict().keys()) == pre_fire_sd_keys
