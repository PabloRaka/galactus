"""
Generate deterministic realistic Parquet shards and a serialized GPT-2 tokenizer blob
for local parity verification and Python-vs-Rust CPU/RAM benchmarking.
"""

import os
import sys
import random
import pyarrow as pa
import pyarrow.parquet as pq

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from nanochat.dataloader import _serialize_tokenizer_for_rust
from nanochat.tokenizer import RustBPETokenizer

OUT_DIR = os.path.join(ROOT_DIR, "data", "bench_shards")

SNIPPETS = [
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "The quick brown fox jumps over 42 lazy dogs near 127.0.0.1:8080 while parsing JSON payloads {\"status\": \"ok\", \"emoji\": \"🚀🔥🧪\"}.\n",
    "fn sgemm_tile(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {\n    for i in 0..n { for k in 0..n { for j in 0..n { c[i*n+j] += a[i*n+k] * b[k*n+j]; } } }\n}\n",
    "In pretraining data pipelines, BOS-aligned best-fit cropping packs variable-length documents into fixed context windows without padding tokens.\n",
    "SELECT tenant_id, COUNT(*), SUM(amount_cents) FROM transactions WHERE created_at >= '2026-01-01' GROUP BY tenant_id ORDER BY 3 DESC LIMIT 100;\n",
    "Edge cases: café, naïve, résumé, 日本語テスト, arithmetic 1234567890 + 987654321, tabs\t\tand\r\nCRLF newlines.\n",
]


def make_doc(rng: random.Random, shard_idx: int, rg_idx: int, row_idx: int) -> str:
    # Mix short (~40 chars), medium (~600 chars), and long (~4000-10000 chars) documents
    bucket = rng.random()
    if bucket < 0.35:
        repeats = 1
    elif bucket < 0.85:
        repeats = rng.randint(3, 12)
    else:
        repeats = rng.randint(35, 90)
    parts = [f"[doc s={shard_idx} rg={rg_idx} id={row_idx}] "]
    for _ in range(repeats):
        parts.append(rng.choice(SNIPPETS))
        if rng.random() < 0.3:
            parts.append(f"num={rng.randint(0, 999999)} ")
    return "".join(parts)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(20261126)
    schema = pa.schema([("text", pa.string())])

    num_shards = 4  # 3 train + 1 val
    num_rgs = 4
    rows_per_rg = 1024

    for shard_idx in range(num_shards):
        out_path = os.path.join(OUT_DIR, f"shard_{shard_idx:05d}.parquet")
        with pq.ParquetWriter(out_path, schema, compression="snappy") as writer:
            for rg_idx in range(num_rgs):
                docs = [make_doc(rng, shard_idx, rg_idx, r) for r in range(rows_per_rg)]
                writer.write_table(pa.table({"text": pa.array(docs, type=pa.string())}))
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"Wrote {out_path} ({num_rgs * rows_per_rg} docs, {size_mb:.2f} MB)")

    tok = RustBPETokenizer.from_pretrained("gpt2")
    tok_path = os.path.join(OUT_DIR, "tokenizer_gpt2.bin")
    blob = _serialize_tokenizer_for_rust(tok)
    with open(tok_path, "wb") as f:
        f.write(blob)
    print(f"Wrote {tok_path} ({len(blob) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
