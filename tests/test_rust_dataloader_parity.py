"""
Anthropic-style Golden Oracle parity verification for the Rust data pipeline.

Uses nanochat's original Python dataloader as the Golden Oracle and compares every
packed batch (inputs, targets) and state_dict checkpoint against the Rust backend.
"""

import gc
import os
import sys
import tempfile
import pyarrow as pa
import pyarrow.parquet as pq
import torch

try:
    import pytest
except ImportError:
    pytest = None

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from nanochat.dataloader import (
    _load_rust_cdylib,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit_rust,
)
from nanochat.tokenizer import RustBPETokenizer

BENCH_SHARDS_DIR = os.path.join(ROOT_DIR, "data", "bench_shards")


def _require_rust_bench_env(need_shards=True):
    try:
        _load_rust_cdylib()
    except (FileNotFoundError, RuntimeError) as e:
        if pytest is not None:
            pytest.skip(str(e))
        raise
    if need_shards and not os.path.isdir(BENCH_SHARDS_DIR):
        msg = f"Benchmark parquet shards not found at {BENCH_SHARDS_DIR}"
        if pytest is not None:
            pytest.skip(msg)
        raise FileNotFoundError(msg)


def report_divergence(name, batch_idx, py_x, rs_x, py_y, rs_y, py_state, rs_state):
    """Print an Anthropic-style checkpoint fingerprint locating the exact first divergence."""
    lines = [f"[ORACLE DIVERGENCE] test={name} batch={batch_idx}"]
    if py_state != rs_state:
        lines.append(f"  state_dict diff: py={py_state} vs rs={rs_state}")
    for tensor_name, py_t, rs_t in [("inputs", py_x, rs_x), ("targets", py_y, rs_y)]:
        if not torch.equal(py_t, rs_t):
            diff_mask = py_t != rs_t
            first_coords = diff_mask.nonzero(as_tuple=False)[0].tolist()
            r, c = first_coords[0], first_coords[1]
            lines.append(
                f"  tensor={tensor_name} first_diff=(row={r}, col={c}) "
                f"py_tok={py_t[r, c].item()} rs_tok={rs_t[r, c].item()} "
                f"total_diff_tokens={int(diff_mask.sum().item())}"
            )
    raise AssertionError("\n".join(lines))


def assert_loaders_match(name, py_loader, rs_loader, num_batches):
    for batch_idx in range(num_batches):
        py_x, py_y, py_state = next(py_loader)
        rs_x, rs_y, rs_state = next(rs_loader)
        py_x_cmp = py_x.long() if py_x.dtype != rs_x.dtype else py_x
        if not (torch.equal(py_x_cmp, rs_x) and torch.equal(py_y, rs_y) and py_state == rs_state):
            report_divergence(name, batch_idx, py_x_cmp, rs_x, py_y, rs_y, py_state, rs_state)


def test_bit_exact_parity_gpt2():
    _require_rust_bench_env()
    tok = RustBPETokenizer.from_pretrained("gpt2")
    kwargs = dict(
        tokenizer=tok,
        B=4,
        T=256,
        split="train",
        tokenizer_threads=4,
        tokenizer_batch_size=64,
        device="cpu",
        buffer_size=200,
        data_dir=BENCH_SHARDS_DIR,
    )
    py_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(**kwargs, backend="python")
    rs_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(**kwargs, backend="rust")
    assert_loaders_match("gpt2_train_20_batches", py_loader, rs_loader, num_batches=20)


def test_custom_rustbpe_split_pattern_parity():
    _require_rust_bench_env()
    pf = pq.ParquetFile(os.path.join(BENCH_SHARDS_DIR, "shard_00000.parquet"))
    docs = pf.read_row_group(0).column("text").to_pylist()[:512]
    tok = RustBPETokenizer.train_from_iterator(iter(docs), vocab_size=1024)

    kwargs = dict(
        tokenizer=tok,
        B=4,
        T=128,
        split="val",
        tokenizer_threads=2,
        tokenizer_batch_size=64,
        device="cpu",
        buffer_size=128,
        data_dir=BENCH_SHARDS_DIR,
    )
    py_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(**kwargs, backend="python")
    rs_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(**kwargs, backend="rust")
    assert_loaders_match("custom_rustbpe_val_10_batches", py_loader, rs_loader, num_batches=10)


def test_resume_state_parity():
    _require_rust_bench_env()
    tok = RustBPETokenizer.from_pretrained("gpt2")
    common = dict(
        tokenizer=tok,
        B=4,
        T=128,
        split="train",
        tokenizer_threads=2,
        tokenizer_batch_size=64,
        device="cpu",
        buffer_size=128,
        data_dir=BENCH_SHARDS_DIR,
    )
    py_init = tokenizing_distributed_data_loader_with_state_bos_bestfit(**common, backend="python")
    rs_init = tokenizing_distributed_data_loader_with_state_bos_bestfit(**common, backend="rust")

    resume_state = None
    for _ in range(5):
        _, _, py_state = next(py_init)
        _, _, rs_state = next(rs_init)
        assert py_state == rs_state
        resume_state = py_state

    py_resumed = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        **common, resume_state_dict=resume_state, backend="python"
    )
    rs_resumed = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        **common, resume_state_dict=resume_state, backend="rust"
    )
    assert_loaders_match("resume_after_5_batches", py_resumed, rs_resumed, num_batches=8)


def test_epoch_wraparound_parity():
    _require_rust_bench_env(need_shards=False)
    tok = RustBPETokenizer.from_pretrained("gpt2")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        # 2 tiny shards (1 train, 1 val) with 2 small row groups to force multi-epoch wrap-around
        schema = pa.schema([("text", pa.string())])
        for shard_idx in range(2):
            path = os.path.join(tmpdir, f"shard_{shard_idx:05d}.parquet")
            with pq.ParquetWriter(path, schema) as writer:
                for rg in range(2):
                    texts = [
                        f"Epoch wrap doc shard={shard_idx} rg={rg} i={i} value={i * 7} 🚀"
                        for i in range(40)
                    ]
                    writer.write_table(pa.table({"text": pa.array(texts, type=pa.string())}))

        kwargs = dict(
            tokenizer=tok,
            B=4,
            T=64,
            split="train",
            tokenizer_threads=2,
            tokenizer_batch_size=16,
            device="cpu",
            buffer_size=32,
            data_dir=tmpdir,
        )
        py_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(**kwargs, backend="python")
        rs_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(**kwargs, backend="rust")
        # 25 batches crosses multiple epochs on 80 short docs
        try:
            assert_loaders_match("epoch_wraparound_25_batches", py_loader, rs_loader, num_batches=25)
        finally:
            py_loader.close()
            rs_loader.close()
            gc.collect()


def test_deterministic_shuffled_mode():
    _require_rust_bench_env()
    tok = RustBPETokenizer.from_pretrained("gpt2")
    bos = tok.get_bos_token_id()
    vocab_size = tok.get_vocab_size()
    common = dict(
        tokenizer=tok,
        B=4,
        T=128,
        split="train",
        tokenizer_threads=2,
        tokenizer_batch_size=64,
        device="cpu",
        buffer_size=128,
        data_dir=BENCH_SHARDS_DIR,
    )

    loader_42_a = tokenizing_distributed_data_loader_with_state_bos_bestfit_rust(**common, shuffle_seed=42)
    loader_42_b = tokenizing_distributed_data_loader_with_state_bos_bestfit_rust(**common, shuffle_seed=42)
    loader_99 = tokenizing_distributed_data_loader_with_state_bos_bestfit_rust(**common, shuffle_seed=99)

    any_diff_99 = False
    for _ in range(6):
        xa, ya, sa = next(loader_42_a)
        xb, yb, sb = next(loader_42_b)
        xc, _, _ = next(loader_99)

        assert torch.equal(xa, xb) and torch.equal(ya, yb) and sa == sb
        assert torch.all(xa[:, 0] == bos), "Every packed row must begin with BOS"
        assert int(xa.min()) >= 0 and int(xa.max()) < vocab_size
        assert int(ya.min()) >= 0 and int(ya.max()) < vocab_size
        if not torch.equal(xa, xc):
            any_diff_99 = True

    assert any_diff_99, "Different shuffle seeds must produce different document orders"


if __name__ == "__main__":
    for fn in [
        test_bit_exact_parity_gpt2,
        test_custom_rustbpe_split_pattern_parity,
        test_resume_state_parity,
        test_epoch_wraparound_parity,
        test_deterministic_shuffled_mode,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
