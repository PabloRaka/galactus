import os
import gc
import json
import random
import tempfile
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from nanochat.dataset import parquets_iter_batched, list_parquet_files, download_indonesian_dataset
from nanochat.dataloader import _document_batches


def create_dummy_parquet(filepath, texts, col_name="text", row_group_size=None):
    table = pa.Table.from_arrays([pa.array(texts)], names=[col_name])
    rgs = row_group_size if row_group_size is not None else (len(texts) // 2 or 1)
    pq.write_table(table, filepath, row_group_size=rgs)


def test_indonesian_dataset_listing_and_iter():
    with tempfile.TemporaryDirectory() as tmpdir:
        f1 = os.path.join(tmpdir, "shard_00000.parquet")
        create_dummy_parquet(f1, ["Indonesia adalah negara kepulauan.", "Bahasa Indonesia adalah bahasa persatuan."])

        files = list_parquet_files(data_dir=tmpdir)
        assert len(files) == 1

        batches = list(parquets_iter_batched(split="train", data_dir=tmpdir))
        assert len(batches) > 0
        all_texts = [t for b in batches for t in b]
        assert any("Indonesia" in t for t in all_texts)
        del batches
        gc.collect()


def test_bilingual_document_batches(monkeypatch):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_climb, \
         tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_indo:

        create_dummy_parquet(os.path.join(tmp_climb, "shard_00000.parquet"), ["ClimbMix English web doc 1", "ClimbMix English web doc 2"] * 10)
        create_dummy_parquet(os.path.join(tmp_indo, "shard_00000.parquet"), ["Artikel ensiklopedia Indonesia 1", "Artikel ensiklopedia Indonesia 2"] * 10)

        monkeypatch.setattr("nanochat.dataloader.list_parquet_files", lambda data_dir=None, **kwargs: (
            [os.path.join(tmp_indo, "shard_00000.parquet")] if data_dir == tmp_indo
            else [os.path.join(tmp_climb, "shard_00000.parquet")]
        ))
        monkeypatch.setattr("nanochat.dataloader.INDONESIAN_DATA_DIR", tmp_indo)

        gen = _document_batches("train", None, tokenizer_batch_size=4, indonesian_ratio=0.5)
        sample_batch, state = next(gen)
        assert len(sample_batch) > 0
        assert isinstance(sample_batch[0], str)

        del gen
        gc.collect()


def _patch_bilingual_dirs(monkeypatch, climb_files, indo_files, indo_dir):
    monkeypatch.setattr(
        "nanochat.dataloader.list_parquet_files",
        lambda data_dir=None, **kwargs: (indo_files if data_dir == indo_dir else climb_files),
    )
    monkeypatch.setattr("nanochat.dataloader.INDONESIAN_DATA_DIR", indo_dir)


def test_bilingual_val_no_leakage(monkeypatch):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_climb, \
         tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_indo:
        climb_files = []
        for idx in range(2):
            p = os.path.join(tmp_climb, f"shard_{idx:05d}.parquet")
            create_dummy_parquet(p, [f"climb_shard_{idx}_doc_{i}" for i in range(4)], row_group_size=2)
            climb_files.append(p)

        indo_files = []
        for idx in range(3):
            p = os.path.join(tmp_indo, f"shard_{idx:05d}.parquet")
            create_dummy_parquet(p, [f"indo_shard_{idx}_doc_{i}" for i in range(4)], row_group_size=2)
            indo_files.append(p)

        _patch_bilingual_dirs(monkeypatch, climb_files, indo_files, tmp_indo)

        gen_train = _document_batches("train", None, tokenizer_batch_size=2, indonesian_ratio=0.5, mix_seed=42)
        try:
            train_texts = [t for _ in range(16) for t in next(gen_train)[0]]
        finally:
            gen_train.close()
        assert any(t.startswith("climb_shard_0_") for t in train_texts)
        assert any(t.startswith("indo_shard_") for t in train_texts)
        assert not any(t.startswith("climb_shard_1_") for t in train_texts)
        assert not any(t.startswith("indo_shard_2_") for t in train_texts)

        gen_val = _document_batches("val", None, tokenizer_batch_size=2, indonesian_ratio=0.5, mix_seed=42)
        try:
            val_texts = [t for _ in range(12) for t in next(gen_val)[0]]
        finally:
            gen_val.close()
            gc.collect()
        assert any(t.startswith("climb_shard_1_") for t in val_texts)
        assert any(t.startswith("indo_shard_2_") for t in val_texts)
        assert all(t.startswith(("climb_shard_1_", "indo_shard_2_")) for t in val_texts)


def test_bilingual_deterministic_seed_and_global_rng_isolation(monkeypatch):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_climb, \
         tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_indo:
        climb_files = []
        indo_files = []
        for idx in range(2):
            pc = os.path.join(tmp_climb, f"shard_{idx:05d}.parquet")
            create_dummy_parquet(pc, [f"climb_s{idx}_d{i}" for i in range(6)], row_group_size=2)
            climb_files.append(pc)
            pi = os.path.join(tmp_indo, f"shard_{idx:05d}.parquet")
            create_dummy_parquet(pi, [f"indo_s{idx}_d{i}" for i in range(6)], row_group_size=2)
            indo_files.append(pi)

        _patch_bilingual_dirs(monkeypatch, climb_files, indo_files, tmp_indo)

        rng_before = random.getstate()
        gen_a = _document_batches("train", None, tokenizer_batch_size=2, indonesian_ratio=0.5, mix_seed=123)
        gen_b = _document_batches("train", None, tokenizer_batch_size=2, indonesian_ratio=0.5, mix_seed=123)
        gen_c = _document_batches("train", None, tokenizer_batch_size=2, indonesian_ratio=0.5, mix_seed=999)
        try:
            seq_a = [next(gen_a)[0] for _ in range(8)]
            rng_after = random.getstate()
            seq_b = [next(gen_b)[0] for _ in range(8)]
            seq_c = [next(gen_c)[0] for _ in range(8)]
        finally:
            gen_a.close()
            gen_b.close()
            gen_c.close()
            gc.collect()

        assert rng_before == rng_after
        assert seq_a == seq_b
        assert seq_a != seq_c


def test_bilingual_resume_advances_state(monkeypatch):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_climb, \
         tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_indo:
        climb_files = []
        indo_files = []
        for idx in range(3):
            pc = os.path.join(tmp_climb, f"shard_{idx:05d}.parquet")
            create_dummy_parquet(pc, [f"climb_s{idx}_d{i}" for i in range(8)], row_group_size=2)
            climb_files.append(pc)
            pi = os.path.join(tmp_indo, f"shard_{idx:05d}.parquet")
            create_dummy_parquet(pi, [f"indo_s{idx}_d{i}" for i in range(8)], row_group_size=2)
            indo_files.append(pi)

        _patch_bilingual_dirs(monkeypatch, climb_files, indo_files, tmp_indo)

        gen1 = _document_batches("train", None, tokenizer_batch_size=2, indonesian_ratio=0.5, mix_seed=7)
        gen2 = None
        try:
            state = None
            for _ in range(6):
                _, state = next(gen1)
            for key in ("pq_idx", "rg_idx", "epoch", "indo_pq_idx", "indo_rg_idx", "indo_epoch", "mix_step"):
                assert key in state
            assert state["rg_idx"] is not None and state["indo_rg_idx"] is not None
            json.dumps(state)

            gen2 = _document_batches("train", state, tokenizer_batch_size=2, indonesian_ratio=0.5, mix_seed=7)
            for _ in range(4):
                b1, s1 = next(gen1)
                b2, s2 = next(gen2)
                assert b1 == b2
                assert s1 == s2
        finally:
            gen1.close()
            if gen2 is not None:
                gen2.close()
            gc.collect()


def test_download_indonesian_dataset_retries_and_cleans_tmp(monkeypatch, tmp_path):
    monkeypatch.setattr("nanochat.dataset.INDONESIAN_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("nanochat.dataset.time.sleep", lambda *_: None)

    calls = {"shard": 0}

    class FakeResponse:
        def __init__(self, json_data=None, chunks=None, fail_mid_stream=False):
            self._json = json_data
            self._chunks = chunks or []
            self._fail_mid_stream = fail_mid_stream

        def raise_for_status(self):
            return None

        def json(self):
            return self._json

        def iter_content(self, chunk_size=1024):
            for c in self._chunks:
                yield c
            if self._fail_mid_stream:
                raise requests.ConnectionError("mid-stream disconnect")

    def fake_get(url, **kwargs):
        if "huggingface.co/api" in url:
            return FakeResponse(json_data=["https://example.com/s0.parquet"])
        calls["shard"] += 1
        if calls["shard"] == 1:
            return FakeResponse(chunks=[b"partial"], fail_mid_stream=True)
        return FakeResponse(chunks=[b"PARQUET_OK"])

    monkeypatch.setattr("nanochat.dataset.requests.get", fake_get)
    ok = download_indonesian_dataset(num_shards=1)
    assert ok is True
    assert calls["shard"] == 2
    assert (tmp_path / "shard_00000.parquet").read_bytes() == b"PARQUET_OK"
    assert not (tmp_path / "shard_00000.parquet.tmp").exists()


if __name__ == "__main__":
    test_indonesian_dataset_listing_and_iter()
    print("test_indonesian_dataset_listing_and_iter passed!")
