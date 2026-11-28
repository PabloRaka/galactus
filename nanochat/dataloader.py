"""
Distributed dataloaders for pretraining.

BOS-aligned bestfit:
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, crops a document to fill exactly
   - 100% utilization (no padding), ~35% tokens cropped at T=2048

Compared to the original tokenizing_distributed_data_loader:
BOS-aligned loses ~35% of tokens to cropping, but ensures that
there are fewer "confusing" tokens in the train/val batches as every token can
now attend back to the BOS token and sees the full context of the document.

Fallback to the original if you have very limited data AND long documents:
https://github.com/karpathy/nanochat/blob/3c3a3d7/nanochat/dataloader.py#L78-L117
"""

import random
import os
import sys
import struct
import ctypes
from functools import lru_cache

import torch
import pyarrow.parquet as pq

from nanochat.common import get_dist_info
from nanochat.dataset import list_parquet_files, INDONESIAN_DATA_DIR


def _document_batches(split, resume_state_dict, tokenizer_batch_size, indonesian_ratio=0.0, data_dir=None, mix_seed=42):
    """
    Infinite iterator over document batches (list of text strings) from parquet files.

    Supports single-source ClimbMix or bilingual mixture with Indonesian corpus.
    Handles DDP sharding and approximate resume. Each yield is (text_batch, state_dict)
    where text_batch is a list of document strings and state_dict tracks shard/row-group
    cursor positions for resumption.
    """
    assert 0.0 <= indonesian_ratio <= 1.0, "indonesian_ratio must be in [0.0, 1.0]"
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()

    warn_on_legacy = ddp_rank == 0 and split == "train" and data_dir is None
    climb_paths = list_parquet_files(data_dir=data_dir, warn_on_legacy=warn_on_legacy)
    assert len(climb_paths) != 0, "No dataset parquet files found, did you run dataset.py?"
    climb_paths = (climb_paths[:-1] if len(climb_paths) > 1 else climb_paths) if split == "train" else climb_paths[-1:]

    indo_paths = list_parquet_files(INDONESIAN_DATA_DIR) if indonesian_ratio > 0.0 else []
    if indo_paths:
        indo_paths = (indo_paths[:-1] if len(indo_paths) > 1 else indo_paths) if split == "train" else indo_paths[-1:]

    resume_pq_idx = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
    resume_rg_idx = resume_state_dict["rg_idx"] if resume_state_dict is not None else None
    resume_epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1

    # Single-stream generator for a list of parquet files with DDP + resume support
    def make_stream(paths, init_pq_idx=0, init_rg_idx=None, init_epoch=1):
        first_pass = True
        resume_rg = init_rg_idx
        ep = init_epoch
        while True:
            p_idx = init_pq_idx if first_pass else 0
            if first_pass and p_idx >= len(paths):
                p_idx = 0
                ep += 1
            while p_idx < len(paths):
                filepath = paths[p_idx]
                pf = pq.ParquetFile(filepath)
                if first_pass and (resume_rg is not None) and (p_idx == init_pq_idx):
                    base_idx = (resume_rg // ddp_world_size) + 1
                    rg_idx = base_idx * ddp_world_size + ddp_rank
                    resume_rg = None
                    if rg_idx >= pf.num_row_groups:
                        p_idx += 1
                        continue
                else:
                    rg_idx = ddp_rank
                while rg_idx < pf.num_row_groups:
                    rg = pf.read_row_group(rg_idx)
                    col_name = "text" if "text" in rg.column_names else rg.column_names[0]
                    batch = rg.column(col_name).to_pylist()
                    batch = [str(x) for x in batch if x]
                    for i in range(0, len(batch), tokenizer_batch_size):
                        yield batch[i:i+tokenizer_batch_size], (p_idx, rg_idx, ep)
                    rg_idx += ddp_world_size
                p_idx += 1
            first_pass = False
            resume_rg = None
            ep += 1

    if not indo_paths or indonesian_ratio <= 0.0:
        for batch, (p_idx, rg_idx, ep) in make_stream(climb_paths, resume_pq_idx, resume_rg_idx, resume_epoch):
            yield batch, {"pq_idx": p_idx, "rg_idx": rg_idx, "epoch": ep}
    else:
        indo_pq_idx = resume_state_dict.get("indo_pq_idx", 0) if resume_state_dict is not None else 0
        indo_rg_idx = resume_state_dict.get("indo_rg_idx", None) if resume_state_dict is not None else None
        indo_epoch = resume_state_dict.get("indo_epoch", 1) if resume_state_dict is not None else 1
        mix_step = resume_state_dict.get("mix_step", 0) if resume_state_dict is not None else 0

        climb_state = [resume_pq_idx, resume_rg_idx, resume_epoch]
        indo_state = [indo_pq_idx, indo_rg_idx, indo_epoch]
        climb_gen = make_stream(climb_paths, *climb_state)
        indo_gen = make_stream(indo_paths, *indo_state)

        while True:
            use_indo = random.Random(f"{mix_seed}:{mix_step}").random() < indonesian_ratio
            mix_step += 1
            if use_indo:
                batch, pos = next(indo_gen)
                indo_state[0], indo_state[1], indo_state[2] = pos
            else:
                batch, pos = next(climb_gen)
                climb_state[0], climb_state[1], climb_state[2] = pos
            yield batch, {
                "pq_idx": climb_state[0],
                "rg_idx": climb_state[1],
                "epoch": climb_state[2],
                "indo_pq_idx": indo_state[0],
                "indo_rg_idx": indo_state[1],
                "indo_epoch": indo_state[2],
                "mix_step": mix_step,
            }


_TOKENIZER_BLOB_CACHE = {}


def _serialize_tokenizer_for_rust(tokenizer) -> bytes:
    """Serialize a RustBPETokenizer / tiktoken Encoding into the NCTK binary blob."""
    enc = tokenizer.enc
    cache_key = (id(enc), tokenizer.get_bos_token_id())
    cached = _TOKENIZER_BLOB_CACHE.get(cache_key)
    if cached is not None:
        return cached

    pat_bytes = enc._pat_str.encode("utf-8")
    ranks = enc._mergeable_ranks
    special = enc._special_tokens

    parts = [
        b"NCTK",
        struct.pack("<II", tokenizer.get_bos_token_id(), len(pat_bytes)),
        pat_bytes,
        struct.pack("<I", len(ranks)),
    ]
    for token_bytes, rank in ranks.items():
        parts.append(struct.pack("<I", len(token_bytes)))
        parts.append(token_bytes)
        parts.append(struct.pack("<I", rank))

    parts.append(struct.pack("<I", len(special)))
    for name, rank in special.items():
        name_bytes = name.encode("utf-8")
        parts.append(struct.pack("<I", len(name_bytes)))
        parts.append(name_bytes)
        parts.append(struct.pack("<I", rank))

    blob = b"".join(parts)
    _TOKENIZER_BLOB_CACHE[cache_key] = blob
    return blob


@lru_cache(maxsize=1)
def _load_rust_cdylib():
    """Load the compiled nanochat_fastdata shared library via ctypes."""
    if sys.platform == "win32":
        lib_name = "nanochat_fastdata.dll"
    elif sys.platform == "darwin":
        lib_name = "libnanochat_fastdata.dylib"
    else:
        lib_name = "libnanochat_fastdata.so"

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lib_path = os.path.join(repo_root, "rust_dataloader", "target", "release", lib_name)
    if not os.path.exists(lib_path):
        raise FileNotFoundError(
            f"Compiled Rust dataloader library not found at {lib_path}. "
            "Build it with: cargo build --release (inside rust_dataloader/)"
        )

    lib = ctypes.CDLL(lib_path)
    lib.nanochat_loader_new.argtypes = [
        ctypes.c_char_p,                  # paths_utf8_ptr
        ctypes.c_size_t,                  # paths_utf8_len
        ctypes.c_char_p,                  # tok_blob_ptr
        ctypes.c_size_t,                  # tok_blob_len
        ctypes.c_size_t,                  # b
        ctypes.c_size_t,                  # t
        ctypes.c_size_t,                  # ddp_rank
        ctypes.c_size_t,                  # ddp_world_size
        ctypes.c_size_t,                  # resume_pq_idx
        ctypes.c_int32,                   # has_resume_rg
        ctypes.c_size_t,                  # resume_rg_idx
        ctypes.c_size_t,                  # resume_epoch
        ctypes.c_size_t,                  # tokenizer_batch_size
        ctypes.c_size_t,                  # buffer_size
        ctypes.c_size_t,                  # num_threads
        ctypes.c_int64,                   # shuffle_seed
    ]
    lib.nanochat_loader_new.restype = ctypes.c_void_p

    lib.nanochat_loader_next_batch.argtypes = [
        ctypes.c_void_p,                  # loader
        ctypes.POINTER(ctypes.c_int64),   # out_row_buf
        ctypes.c_size_t,                  # out_row_buf_len
        ctypes.POINTER(ctypes.c_uint64),  # out_pq_idx
        ctypes.POINTER(ctypes.c_uint64),  # out_rg_idx
        ctypes.POINTER(ctypes.c_uint64),  # out_epoch
    ]
    lib.nanochat_loader_next_batch.restype = ctypes.c_int32

    lib.nanochat_loader_free.argtypes = [ctypes.c_void_p]
    lib.nanochat_loader_free.restype = None
    return lib


def tokenizing_distributed_data_loader_with_state_bos_bestfit_rust(
    tokenizer, B, T, split,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000, shuffle_seed=-1, data_dir=None
):
    """
    Full-Rust drop-in replacement for tokenizing_distributed_data_loader_with_state_bos_bestfit.
    Executes Parquet reading, parallel BPE tokenization, optional shuffling, and BOS-aligned
    best-fit packing inside Rust, crossing FFI once per batch directly into row_buffer.
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    warn_on_legacy = ddp_rank == 0 and split == "train" and data_dir is None
    parquet_paths = list_parquet_files(data_dir=data_dir, warn_on_legacy=warn_on_legacy)
    assert len(parquet_paths) != 0, "No dataset parquet files found, did you run dataset.py?"
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]

    resume_pq_idx = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
    resume_rg_idx = resume_state_dict["rg_idx"] if resume_state_dict is not None else None
    resume_epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1

    paths_bytes = "\n".join(parquet_paths).encode("utf-8")
    tok_blob = _serialize_tokenizer_for_rust(tokenizer)
    lib = _load_rust_cdylib()

    handle = lib.nanochat_loader_new(
        paths_bytes,
        len(paths_bytes),
        tok_blob,
        len(tok_blob),
        B,
        T,
        ddp_rank,
        ddp_world_size,
        resume_pq_idx,
        1 if resume_rg_idx is not None else 0,
        resume_rg_idx if resume_rg_idx is not None else 0,
        resume_epoch,
        tokenizer_batch_size,
        buffer_size,
        tokenizer_threads,
        shuffle_seed,
    )
    if not handle:
        raise RuntimeError("Failed to initialize RustDataLoader (see stderr for details)")

    row_capacity = T + 1
    use_cuda = torch.device(device).type == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long)
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device)
    cpu_inputs = cpu_buffer[:B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    row_ptr = ctypes.cast(row_buffer.data_ptr(), ctypes.POINTER(ctypes.c_int64))
    row_len = B * row_capacity
    out_pq = ctypes.c_uint64(0)
    out_rg = ctypes.c_uint64(0)
    out_ep = ctypes.c_uint64(1)

    try:
        while True:
            rc = lib.nanochat_loader_next_batch(
                handle,
                row_ptr,
                row_len,
                ctypes.byref(out_pq),
                ctypes.byref(out_rg),
                ctypes.byref(out_ep),
            )
            if rc != 0:
                raise RuntimeError(f"nanochat_loader_next_batch failed with code {rc}")

            cpu_inputs.copy_(row_buffer[:, :-1])
            cpu_targets.copy_(row_buffer[:, 1:])
            state_dict = {"pq_idx": out_pq.value, "rg_idx": out_rg.value, "epoch": out_ep.value}
            gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
            yield inputs, targets, state_dict
    finally:
        lib.nanochat_loader_free(handle)


def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000, indonesian_ratio=0.0, data_dir=None, backend=None, shuffle_seed=-1, mix_seed=42
):
    """
    BOS-aligned dataloader with Best-Fit Cropping and optional Indonesian bilingual support.

    Reduces token waste compared to simple greedy cropping by searching a buffer
    for documents that fit well, while maintaining 100% utilization (no padding).
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"

    resolved_backend = backend if backend is not None else os.environ.get("NANOCHAT_DATALOADER_BACKEND", "python")
    if resolved_backend == "rust":
        if indonesian_ratio > 0.0:
            raise ValueError("backend='rust' does not support indonesian_ratio > 0.0; use backend='python' or Pattern C pre-tokenized shards.")
        yield from tokenizing_distributed_data_loader_with_state_bos_bestfit_rust(
            tokenizer=tokenizer,
            B=B,
            T=T,
            split=split,
            tokenizer_threads=tokenizer_threads,
            tokenizer_batch_size=tokenizer_batch_size,
            device=device,
            resume_state_dict=resume_state_dict,
            buffer_size=buffer_size,
            shuffle_seed=shuffle_seed,
            data_dir=data_dir,
        )
        return

    row_capacity = T + 1
    batches = _document_batches(split, resume_state_dict, tokenizer_batch_size, indonesian_ratio=indonesian_ratio, data_dir=data_dir, mix_seed=mix_seed)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    last_state = {"pq_idx": 0, "rg_idx": 0, "epoch": 1}

    def refill_buffer():
        nonlocal last_state
        doc_batch, last_state = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        for tokens in token_lists:
            doc_buffer.append(tokens)

    # Pre-allocate buffers once: pack directly into double-buffered pinned int32 [B, T+1]
    # (~4x less HtoD PCIe traffic than int64 [2, B, T]); inputs stay int32 (matching chat_sft.py)
    # and targets widen to int64 on-device into contiguous persistent buffers.
    use_cuda = torch.device(device).type == "cuda"
    cpu_slots = [torch.empty((B, row_capacity), dtype=torch.int32, pin_memory=use_cuda) for _ in range(2)]
    slot_events = [torch.cuda.Event() if use_cuda else None for _ in range(2)]
    slot_idx = 0
    gpu_row = torch.empty((B, row_capacity), dtype=torch.int32, device=device)
    inputs = torch.empty((B, T), dtype=torch.int32, device=device)
    targets = torch.empty((B, T), dtype=torch.int64, device=device)

    while True:
        s = slot_idx
        slot_idx ^= 1
        if slot_events[s] is not None:
            slot_events[s].synchronize()  # ensure previous async HtoD from this slot completed
        row_buffer = cpu_slots[s]

        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    doc_len = len(doc)
                    row_buffer[row_idx, pos:pos + doc_len] = torch.tensor(doc, dtype=torch.int32)
                    pos += doc_len
                else:
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.int32)
                    pos += remaining

        state_dict = dict(last_state)
        gpu_row.copy_(row_buffer, non_blocking=use_cuda)
        if slot_events[s] is not None:
            slot_events[s].record()
        inputs.copy_(gpu_row[:, :-1])
        targets.copy_(gpu_row[:, 1:])
        yield inputs, targets, state_dict


def tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield inputs, targets
