"""
Pattern C Multi-GPU Parity & Correctness Suite:
  1. Bit-exact Golden Oracle parity (world_size=1, shuffle_seed=-1) against original Python dataloader.
  2. Dynamic max_seq_len flexibility (T=128, 512, 2048, 4096) from one .tok.bin/.tok.idx dataset.
  3. Multi-GPU DDP disjointness & deterministic repeatability (world_size=4 and 8).
  4. Exact mid-epoch binary snapshot save_state/load_state resume parity.
  5. CUDA int32 single-buffer HtoD vs int64 parity on nanochat.gpt.GPT forward+backward.
"""

import os
import sys
import torch

try:
    import pytest
except ImportError:
    pytest = None

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.fast_dataloader import PretokDataLoader, _load_rust_pretok_lib
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer

BENCH_SHARDS_DIR = os.path.join(ROOT_DIR, "data", "bench_shards")
PRETOK_SHARDS_DIR = os.path.join(ROOT_DIR, "data", "pretok_shards")


def _require_pretok_env(need_bench_shards=False):
    try:
        _load_rust_pretok_lib()
    except (FileNotFoundError, RuntimeError) as e:
        if pytest is not None:
            pytest.skip(str(e))
        raise
    if not os.path.isdir(PRETOK_SHARDS_DIR):
        msg = f"Pretokenized shards not found at {PRETOK_SHARDS_DIR}"
        if pytest is not None:
            pytest.skip(msg)
        raise FileNotFoundError(msg)
    if need_bench_shards and not os.path.isdir(BENCH_SHARDS_DIR):
        msg = f"Benchmark parquet shards not found at {BENCH_SHARDS_DIR}"
        if pytest is not None:
            pytest.skip(msg)
        raise FileNotFoundError(msg)


def test_oracle_parity_world1():
    _require_pretok_env(need_bench_shards=True)
    tok = RustBPETokenizer.from_pretrained("gpt2")
    py_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer=tok,
        B=4,
        T=256,
        split="train",
        tokenizer_threads=2,
        tokenizer_batch_size=128,
        device="cpu",
        buffer_size=200,
        data_dir=BENCH_SHARDS_DIR,
        backend="python",
    )
    pc_loader_i64 = PretokDataLoader(
        pretok_dir=PRETOK_SHARDS_DIR,
        B=4,
        T=256,
        split="train",
        device="cpu",
        refill_batch_size=128,
        buffer_size=200,
        shuffle_seed=-1,
        dtype=torch.int64,
    )
    pc_loader_i32 = PretokDataLoader(
        pretok_dir=PRETOK_SHARDS_DIR,
        B=4,
        T=256,
        split="train",
        device="cpu",
        refill_batch_size=128,
        buffer_size=200,
        shuffle_seed=-1,
        dtype=torch.int32,
    )

    try:
        for b_idx in range(20):
            py_x, py_y, _ = next(py_loader)
            x64, y64, _ = next(pc_loader_i64)
            x32, y32, _ = next(pc_loader_i32)

            assert py_x.dtype == torch.int32 and x32.dtype == torch.int32
            py_x_i64 = py_x.long()
            if not (torch.equal(py_x_i64, x64) and torch.equal(py_y, y64)):
                diff = (py_x_i64 != x64).nonzero(as_tuple=False)[0].tolist()
                raise AssertionError(
                    f"Oracle mismatch (i64) at batch={b_idx} coord={diff}: "
                    f"py={py_x_i64[diff[0], diff[1]].item()} vs pc={x64[diff[0], diff[1]].item()}"
                )
            assert torch.equal(py_x_i64, x32.long()), f"i32 inputs mismatch at batch={b_idx}"
            assert torch.equal(py_y, y32), f"i32 targets mismatch at batch={b_idx}"
    finally:
        pc_loader_i64.close()
        pc_loader_i32.close()


def test_dynamic_max_seq_len():
    _require_pretok_env()
    tok = RustBPETokenizer.from_pretrained("gpt2")
    bos = tok.get_bos_token_id()
    vocab_size = tok.get_vocab_size()

    for seq_len in (128, 512, 2048, 4096):
        loader = PretokDataLoader(
            pretok_dir=PRETOK_SHARDS_DIR,
            B=2,
            T=seq_len,
            split="train",
            device="cpu",
            buffer_size=200,
            shuffle_seed=42,
        )
        try:
            x, y, _ = next(loader)
            assert x.shape == (2, seq_len) and y.shape == (2, seq_len)
            assert torch.all(x[:, 0] == bos), f"Missing BOS at T={seq_len}"
            assert int(x.min()) >= 0 and int(x.max()) < vocab_size
            assert int(y.min()) >= 0 and int(y.max()) < vocab_size
        finally:
            loader.close()


def test_multirank_ddp_disjointness():
    _require_pretok_env()
    tok = RustBPETokenizer.from_pretrained("gpt2")
    bos = tok.get_bos_token_id()

    for world_size in (4, 8):
        seen_rows = set()
        rank_batches = []
        for rank in range(world_size):
            loader = PretokDataLoader(
                pretok_dir=PRETOK_SHARDS_DIR,
                B=4,
                T=256,
                split="train",
                device="cpu",
                ddp_rank=rank,
                ddp_world_size=world_size,
                refill_batch_size=64,
                buffer_size=128,
                shuffle_seed=42,
            )
            try:
                batches = []
                for _ in range(4):
                    x, y, _ = next(loader)
                    assert torch.all(x[:, 0] == bos)
                    for row in x.tolist():
                        trow = tuple(row)
                        assert trow not in seen_rows, f"Duplicate row across ranks at world_size={world_size}"
                        seen_rows.add(trow)
                    batches.append((x.clone(), y.clone()))
                rank_batches.append(batches)
            finally:
                loader.close()

        # Verify deterministic repeatability on rank 1
        r1_repeat = PretokDataLoader(
            pretok_dir=PRETOK_SHARDS_DIR,
            B=4,
            T=256,
            split="train",
            device="cpu",
            ddp_rank=1,
            ddp_world_size=world_size,
            refill_batch_size=64,
            buffer_size=128,
            shuffle_seed=42,
        )
        try:
            for exp_x, exp_y in rank_batches[1]:
                ax, ay, _ = next(r1_repeat)
                assert torch.equal(exp_x, ax) and torch.equal(exp_y, ay)
        finally:
            r1_repeat.close()


def test_exact_snapshot_resume():
    _require_pretok_env()
    loader = PretokDataLoader(
        pretok_dir=PRETOK_SHARDS_DIR,
        B=4,
        T=256,
        split="train",
        device="cpu",
        ddp_rank=2,
        ddp_world_size=4,
        buffer_size=150,
        shuffle_seed=777,
    )
    try:
        for _ in range(5):
            next(loader)
        snap = loader.save_state()
        expected = [tuple(t.clone() for t in next(loader)[:2]) for _ in range(5)]
    finally:
        loader.close()

    resumed = PretokDataLoader(
        pretok_dir=PRETOK_SHARDS_DIR,
        B=4,
        T=256,
        split="train",
        device="cpu",
        ddp_rank=2,
        ddp_world_size=4,
        buffer_size=150,
        shuffle_seed=777,
    )
    try:
        resumed.load_state(snap)
        for i, (exp_x, exp_y) in enumerate(expected):
            ax, ay, _ = next(resumed)
            assert torch.equal(ax, exp_x) and torch.equal(ay, exp_y), f"Resume mismatch at step {i}"
    finally:
        resumed.close()


def test_cuda_int32_vs_int64_gpt_parity():
    _require_pretok_env()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = RustBPETokenizer.from_pretrained("gpt2")
    cfg = GPTConfig(
        sequence_len=128,
        vocab_size=tok.get_vocab_size(),
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=64,
        window_pattern="L",
    )

    torch.manual_seed(1234)
    model_64 = GPT(cfg).to(device)
    model_64.init_weights()
    torch.manual_seed(1234)
    model_32 = GPT(cfg).to(device)
    model_32.init_weights()

    l64 = PretokDataLoader(PRETOK_SHARDS_DIR, B=4, T=128, device=device, buffer_size=128, shuffle_seed=11, dtype=torch.int64)
    l32 = PretokDataLoader(PRETOK_SHARDS_DIR, B=4, T=128, device=device, buffer_size=128, shuffle_seed=11, dtype=torch.int32)
    try:
        x64, y64, _ = next(l64)
        x32, y32, _ = next(l32)
        assert x32.dtype == torch.int32 and y32.dtype == torch.int64

        loss64 = model_64(x64, targets=y64)
        loss64.backward()
        loss32 = model_32(x32, targets=y32)
        loss32.backward()

        assert abs(loss64.item() - loss32.item()) == 0.0, f"Loss diff: {loss64.item()} vs {loss32.item()}"
        for (n1, p1), (n2, p2) in zip(model_64.named_parameters(), model_32.named_parameters()):
            if p1.grad is not None:
                max_diff = (p1.grad - p2.grad).abs().max().item()
                assert max_diff == 0.0, f"Grad diff on {n1}: {max_diff}"
    finally:
        l64.close()
        l32.close()


if __name__ == "__main__":
    for fn in [
        test_oracle_parity_world1,
        test_dynamic_max_seq_len,
        test_multirank_ddp_disjointness,
        test_exact_snapshot_resume,
        test_cuda_int32_vs_int64_gpt_parity,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
