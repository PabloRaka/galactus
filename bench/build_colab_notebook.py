"""
Generates a self-contained Jupyter notebook (`colab_rust_dataloader_experiment.ipynb`)
for running the nanochat Rust Data Pipeline (Parquet -> BPE -> Shuffle -> Best-Fit Packing)
Oracle parity suite and Linux OS-level CPU/RAM benchmark on Google Colab via the
VS Code / Antigravity `google.colab` extension.
"""

import base64
import io
import json
import os
import tarfile
import tempfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_NOTEBOOK = os.path.join(ROOT_DIR, "colab_rust_dataloader_experiment.ipynb")

BUNDLE_FILES = [
    "rust_dataloader/.cargo/config.toml",
    "rust_dataloader/Cargo.toml",
    "rust_dataloader/src/lib.rs",
    "rust_dataloader/src/pretok.rs",
    "rust_dataloader/src/bin/bench_rust_pipeline.rs",
    "rust_dataloader/src/bin/pretokenize.rs",
    "rust_dataloader/src/bin/bench_pretok_pipeline.rs",
    "nanochat/dataloader.py",
    "nanochat/fast_dataloader.py",
    "bench/make_test_shards.py",
    "bench/bench_dataloader.py",
    "bench/bench_multirank_pattern_c.py",
    "tests/test_rust_dataloader_parity.py",
    "tests/test_pretok_pipeline.py",
]


def make_payload_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in BUNDLE_FILES:
            full = os.path.join(ROOT_DIR, rel)
            if not os.path.exists(full):
                raise FileNotFoundError(f"Missing bundle file: {full}")
            tf.add(full, arcname=rel)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


def build_notebook() -> dict:
    payload_b64 = make_payload_b64()

    cells = [
        md_cell(
            """# Nanochat Rust Data Pipeline Experiment (Google Colab)

Replaces `nanochat`'s Python data pipeline (**Parquet streaming -> BPE tokenizing -> deterministic shuffling -> BOS-aligned best-fit packing**) with a single-crossing Rust `cdylib` + standalone Rust binary, verified with **Anthropic's Golden Oracle methodology** (`migrating-api-to-rust`).

### How to run in Antigravity / VS Code (`google.colab` extension)
1. Click **Select Kernel** (top-right) -> **Colab** -> connect/create a Colab server.
2. Click **Run All** (this notebook is 100% self-contained — no manual file uploads or GitHub push needed)."""
        ),
        code_cell(
            """# 1. Inspect Colab hardware & install Rust toolchain + Python dependencies
import os, shutil, subprocess

print("=== Hardware ===")
!lscpu | grep -E "Model name|CPU\\(s\\)|Thread|Core" || nproc
!free -h
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "No GPU (CPU runtime)"

cargo_bin = os.path.expanduser("~/.cargo/bin")
if cargo_bin not in os.environ["PATH"]:
    os.environ["PATH"] = f"{cargo_bin}:{os.environ['PATH']}"

if shutil.which("cargo") is None:
    print("\\nInstalling Rust toolchain via rustup...")
    !curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal

!rustc --version
!cargo --version

print("\\nInstalling Python dependencies...")
!pip install -q pyarrow tiktoken rustbpe filelock psutil numpy"""
        ),
        code_cell(
            f"""# 2. Clone karpathy/nanochat and unpack the embedded Rust dataloader bundle
import base64, io, os, subprocess, tarfile

REPO_DIR = "/content/nanochat"
if not os.path.exists(os.path.join(REPO_DIR, ".git")):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/karpathy/nanochat.git", REPO_DIR], check=True)
else:
    print("Repo already cloned at", REPO_DIR)

PAYLOAD_B64 = "{payload_b64}"
raw_tar_gz = base64.b64decode(PAYLOAD_B64)
with tarfile.open(fileobj=io.BytesIO(raw_tar_gz), mode="r:gz") as tf:
    tf.extractall(REPO_DIR)
    print("Unpacked files:")
    for member in tf.getmembers():
        print(" -", member.name)"""
        ),
        code_cell(
            """# 3. Unit-test and compile Rust dataloader (cdylib + standalone binary)
%cd /content/nanochat/rust_dataloader
!cargo test --release
!cargo build --release
!ls -lh target/release/libnanochat_fastdata.so target/release/bench_rust_pipeline"""
        ),
        code_cell(
            """# 4. Generate realistic Parquet test/benchmark shards (+ GPT-2 tokenizer blob)
%cd /content/nanochat
!python bench/make_test_shards.py
# Optional: to benchmark on real ClimbMix shards instead, uncomment:
# !python -m nanochat.dataset -n 2"""
        ),
        code_cell(
            """# 5. Anthropic-Style Golden Oracle Parity Verification (0 token mismatches required)
%cd /content/nanochat
!python tests/test_rust_dataloader_parity.py"""
        ),
        code_cell(
            """# 6. Honest Linux OS-Level CPU & RAM Benchmark (Python vs Rust-cdylib vs Pure Rust)
import os, torch
%cd /content/nanochat
threads = min(4, os.cpu_count() or 2)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Benchmarking with threads={threads}, device={device}")
!python bench/bench_dataloader.py --B 8 --T 512 --batches 100 --threads {threads} --device {device}"""
        ),
        code_cell(
            """# 7. End-to-End nanochat.gpt.GPT Smoke Test fed by Rust DataLoader
import os, sys, torch
sys.path.insert(0, "/content/nanochat")

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit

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
model = GPT(cfg).to(device)
model.init_weights()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer=tok,
    B=4,
    T=128,
    split="train",
    tokenizer_threads=min(4, os.cpu_count() or 2),
    tokenizer_batch_size=64,
    device=device,
    buffer_size=128,
    data_dir="/content/nanochat/data/bench_shards",
    backend="rust",
    shuffle_seed=42,
)

for step in range(3):
    x, y, state = next(loader)
    opt.zero_grad(set_to_none=True)
    loss = model(x, targets=y)
    loss.backward()
    opt.step()
    print(f"step={step} | device={device} | loss={loss.item():.4f} | state={state}")"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
        },
        "cells": cells,
    }


def main():
    nb = build_notebook()
    with open(OUT_NOTEBOOK, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {OUT_NOTEBOOK} ({os.path.getsize(OUT_NOTEBOOK) / 1024:.1f} KB)")

    # Self-test: parse JSON and verify embedded tar.gz unpacks all 8 files cleanly
    with open(OUT_NOTEBOOK, "r", encoding="utf-8") as f:
        parsed = json.load(f)
    cell3_src = "".join(parsed["cells"][2]["source"])
    marker = 'PAYLOAD_B64 = "'
    start = cell3_src.index(marker) + len(marker)
    end = cell3_src.index('"', start)
    b64_str = cell3_src[start:end]
    with tempfile.TemporaryDirectory() as tmpdir:
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64_str)), mode="r:gz") as tf:
            tf.extractall(tmpdir)
        for rel in BUNDLE_FILES:
            unpacked = os.path.join(tmpdir, rel)
            assert os.path.exists(unpacked) and os.path.getsize(unpacked) > 0, f"Missing unpacked {rel}"
    print(f"Verified embedded bundle unpacks all {len(BUNDLE_FILES)} files cleanly.")


if __name__ == "__main__":
    main()
