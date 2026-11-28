"""
Offline Stage 1 Pre-Tokenizer CLI wrapper for Pattern C (.tok.bin + .tok.idx).

Exports the active nanochat/Galactus tokenizer into the NCTK binary format and
invokes the compiled Rust `pretokenize` binary on a directory of Parquet shards.

Example:
    python -m scripts.pretokenize --input-dir ~/.cache/nanochat/base_data_climbmix --output-dir ~/.cache/nanochat/pretok
"""

import argparse
import os
import subprocess
import sys

from nanochat.dataloader import _serialize_tokenizer_for_rust
from nanochat.dataset import DATA_DIR
from nanochat.tokenizer import RustBPETokenizer, get_tokenizer


def _pretokenize_binary_path() -> str:
    exe = "pretokenize.exe" if sys.platform == "win32" else "pretokenize"
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(repo_root, "rust_dataloader", "target", "release", exe)


def pretokenize_directory(input_dir, output_dir, tokenizer=None, threads=None, keep_blob=False):
    """Export `tokenizer` as NCTK and pre-tokenize all Parquet shards in `input_dir`."""
    bin_path = _pretokenize_binary_path()
    if not os.path.exists(bin_path):
        raise FileNotFoundError(
            f"Compiled Rust pretokenize binary not found at {bin_path}. "
            "Build it with: cargo build --release (inside rust_dataloader/)"
        )

    tok = tokenizer if tokenizer is not None else get_tokenizer()
    n_threads = threads if threads is not None else (os.cpu_count() or 2)
    os.makedirs(output_dir, exist_ok=True)
    blob_path = os.path.join(output_dir, "tokenizer.nctk.bin")

    with open(blob_path, "wb") as f:
        f.write(_serialize_tokenizer_for_rust(tok))

    try:
        subprocess.run(
            [
                bin_path,
                "--input-dir", os.path.abspath(input_dir),
                "--output-dir", os.path.abspath(output_dir),
                "--tok-blob", blob_path,
                "--threads", str(n_threads),
            ],
            check=True,
        )
    finally:
        if not keep_blob and os.path.exists(blob_path):
            os.remove(blob_path)


def main():
    parser = argparse.ArgumentParser(description="Pre-tokenize Parquet shards into Pattern C format")
    parser.add_argument("--input-dir", type=str, default=DATA_DIR, help="directory containing *.parquet shards")
    parser.add_argument("--output-dir", type=str, required=True, help="output directory for .tok.bin/.tok.idx shards")
    parser.add_argument("--tokenizer-dir", type=str, default=None, help="directory containing tokenizer.pkl (default: active nanochat tokenizer)")
    parser.add_argument("--pretrained", type=str, default=None, help="optional tiktoken pretrained name (e.g. gpt2)")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 2, help="Rust Rayon worker threads")
    parser.add_argument("--keep-blob", action="store_true", help="keep intermediate tokenizer.nctk.bin inside output-dir")
    args = parser.parse_args()

    if args.pretrained:
        tok = RustBPETokenizer.from_pretrained(args.pretrained)
    elif args.tokenizer_dir:
        tok = RustBPETokenizer.from_directory(args.tokenizer_dir)
    else:
        tok = get_tokenizer()

    pretokenize_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        tokenizer=tok,
        threads=args.threads,
        keep_blob=args.keep_blob,
    )


if __name__ == "__main__":
    main()
