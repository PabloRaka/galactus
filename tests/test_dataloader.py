"""
Unit and round-trip tests for pure-PyTorch int32 double-buffered dataloader and Pattern C integration.

python -m pytest tests/test_dataloader.py -v
"""

import base64
import gc
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.fast_dataloader import PretokDataLoader, _load_rust_pretok_lib
from nanochat.gpt import GPT, GPTConfig
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from scripts.pretokenize import _pretokenize_binary_path, pretokenize_directory


def _write_synthetic_shards(raw_dir, num_shards=2, docs_per_shard=24):
    os.makedirs(raw_dir, exist_ok=True)
    for s in range(num_shards):
        texts = [
            f"Document shard {s} item {i}: Indonesia Raya & ClimbMix pretraining text {i * 13}."
            for i in range(docs_per_shard)
        ]
        table = pa.Table.from_arrays([pa.array(texts)], names=["text"])
        pq.write_table(table, os.path.join(raw_dir, f"shard_{s:05d}.parquet"), row_group_size=12)


def _train_tiny_tokenizer():
    corpus = [
        "Document shard 0 item 1: Indonesia Raya & ClimbMix pretraining text.",
        "Selamat pagi dunia, ini pengujian tokenizer dan pretraining Rust.",
        "0123456789 def foo(x): return x + 1",
    ] * 12
    return RustBPETokenizer.train_from_iterator(iter(corpus), 256 + len(SPECIAL_TOKENS) + 48)


def test_python_dataloader_int32_inputs_int64_targets_and_contiguous(tmp_path):
    raw_dir = tmp_path / "raw_shards"
    _write_synthetic_shards(str(raw_dir), num_shards=2, docs_per_shard=24)
    tok = _train_tiny_tokenizer()
    bos = tok.get_bos_token_id()

    kwargs = dict(
        tokenizer=tok,
        B=2,
        T=24,
        split="train",
        tokenizer_threads=2,
        tokenizer_batch_size=8,
        device="cpu",
        buffer_size=12,
        data_dir=str(raw_dir),
    )
    loader_a = tokenizing_distributed_data_loader_with_state_bos_bestfit(**kwargs)
    loader_b = tokenizing_distributed_data_loader_with_state_bos_bestfit(**kwargs)
    try:
        for _ in range(4):
            xa, ya, sa = next(loader_a)
            xb, yb, sb = next(loader_b)
            assert xa.dtype == torch.int32 and ya.dtype == torch.int64
            assert xa.is_contiguous() and ya.is_contiguous()
            assert torch.all(xa[:, 0] == bos)
            assert torch.equal(ya[:, :-1], xa[:, 1:].long())
            assert torch.equal(xa, xb) and torch.equal(ya, yb) and sa == sb
            assert set(sa.keys()) == {"pq_idx", "rg_idx", "epoch"}
    finally:
        loader_a.close()
        loader_b.close()
        gc.collect()

    val_loader = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer=tok, B=2, T=24, split="val", tokenizer_threads=2,
        tokenizer_batch_size=8, device="cpu", buffer_size=12, data_dir=str(raw_dir),
    )
    try:
        vx, vy = next(val_loader)
        assert vx.dtype == torch.int32 and vy.dtype == torch.int64
    finally:
        val_loader.close()
        gc.collect()


def test_pretokenize_cli_and_loader_roundtrip(tmp_path):
    if not os.path.exists(_pretokenize_binary_path()):
        pytest.skip("Compiled pretokenize binary not built")
    try:
        _load_rust_pretok_lib()
    except (FileNotFoundError, RuntimeError) as e:
        pytest.skip(str(e))

    raw_dir = tmp_path / "raw_shards"
    pretok_dir = tmp_path / "pretok_shards"
    _write_synthetic_shards(str(raw_dir), num_shards=2, docs_per_shard=24)
    tok = _train_tiny_tokenizer()
    bos = tok.get_bos_token_id()

    pretokenize_directory(str(raw_dir), str(pretok_dir), tokenizer=tok, threads=2)
    assert not (pretok_dir / "tokenizer.nctk.bin").exists()
    assert (pretok_dir / "shard_00000.tok.bin").exists()
    assert (pretok_dir / "shard_00001.tok.idx").exists()

    with PretokDataLoader(str(pretok_dir), B=2, T=24, split="train", device="cpu", buffer_size=12, shuffle_seed=42) as loader:
        for _ in range(3):
            x, y, state = next(loader)
            assert x.dtype == torch.int32 and y.dtype == torch.int64
            assert torch.all(x[:, 0] == bos)
            assert "doc_cursor" in state and "epoch" in state

        snap_b64 = base64.b64encode(loader.save_state()).decode("ascii")
        saved_meta = json.loads(json.dumps({**state, "pretok_snapshot_b64": snap_b64}))
        exp_x, exp_y, _ = next(loader)
        exp_x, exp_y = exp_x.clone(), exp_y.clone()

    with PretokDataLoader(str(pretok_dir), B=2, T=24, split="train", device="cpu", buffer_size=12, shuffle_seed=42) as resumed:
        resumed.load_state(base64.b64decode(saved_meta["pretok_snapshot_b64"]))
        rx, ry, _ = next(resumed)
        assert torch.equal(rx, exp_x) and torch.equal(ry, exp_y)

    # Verify evaluate_bpb compatibility with a 2-tuple closing val adapter
    cfg = GPTConfig(sequence_len=24, vocab_size=tok.get_vocab_size(), n_layer=1, n_head=2, n_kv_head=2, n_embd=32, window_pattern="L")
    model = GPT(cfg)
    model.init_weights()
    token_bytes = torch.full((tok.get_vocab_size(),), 2, dtype=torch.int32)
    token_bytes[bos] = 0

    def val_adapter():
        with PretokDataLoader(str(pretok_dir), B=2, T=24, split="val", device="cpu", buffer_size=12, shuffle_seed=-1) as vl:
            for vx, vy, _ in vl:
                yield vx, vy

    vg = val_adapter()
    try:
        bpb = evaluate_bpb(model, vg, steps=1, token_bytes=token_bytes)
        assert bpb > 0.0
    finally:
        vg.close()
        gc.collect()
