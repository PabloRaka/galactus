"""
Honest Win32 OS-level CPU & RAM benchmark comparing:
  1. python          : original nanochat Python dataloader (pyarrow -> tiktoken -> Python best-fit)
  2. rust-cdylib     : nanochat with Rust cdylib drop-in (single zero-copy FFI call per batch)
  3. rust-standalone : pure Rust binary (zero Python / PyTorch runtime overhead)

Measures Win32 PeakWorkingSetSize, PrivateUsage, and GetProcessTimes (User + Kernel CPU)
on isolated child process handles before closing, plus post-import steady-state RAM delta.
"""

import argparse
import ctypes
from ctypes import wintypes
import json
import os
import subprocess
import sys
import time
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data", "bench_shards")
TOK_BLOB = os.path.join(DATA_DIR, "tokenizer_gpt2.bin")
RUST_BIN = os.path.join(
    ROOT_DIR,
    "rust_dataloader",
    "target",
    "release",
    "bench_rust_pipeline.exe" if sys.platform == "win32" else "bench_rust_pipeline",
)


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", wintypes.DWORD),
        ("dwHighDateTime", wintypes.DWORD),
    ]


def _filetime_to_seconds(ft: FILETIME) -> float:
    ticks = (ft.dwHighDateTime << 32) | ft.dwLowDateTime
    return ticks * 1e-7  # 100-nanosecond intervals


def _query_win32_process_metrics(handle: int) -> dict:
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    pmc = PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    ok_mem = psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
    if not ok_mem:
        raise ctypes.WinError(ctypes.get_last_error())

    ft_create, ft_exit, ft_kernel, ft_user = FILETIME(), FILETIME(), FILETIME(), FILETIME()
    ok_time = kernel32.GetProcessTimes(
        handle,
        ctypes.byref(ft_create),
        ctypes.byref(ft_exit),
        ctypes.byref(ft_kernel),
        ctypes.byref(ft_user),
    )
    if not ok_time:
        raise ctypes.WinError(ctypes.get_last_error())

    user_s = _filetime_to_seconds(ft_user)
    kernel_s = _filetime_to_seconds(ft_kernel)
    return {
        "peak_rss_mb": pmc.PeakWorkingSetSize / (1024 * 1024),
        "private_mb": pmc.PrivateUsage / (1024 * 1024),
        "peak_pagefile_mb": pmc.PeakPagefileUsage / (1024 * 1024),
        "cpu_user_s": user_s,
        "cpu_kernel_s": kernel_s,
        "cpu_total_s": user_s + kernel_s,
    }


def _query_posix_rusage(rusage) -> dict:
    user_s = float(rusage.ru_utime)
    kernel_s = float(rusage.ru_stime)
    # Linux reports ru_maxrss in KiB; macOS reports it in bytes.
    rss_div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return {
        "peak_rss_mb": float(rusage.ru_maxrss) / rss_div,
        "private_mb": None,
        "cpu_user_s": user_s,
        "cpu_kernel_s": kernel_s,
        "cpu_total_s": user_s + kernel_s,
    }


def _batch_digest_u64(row_buf_np: np.ndarray) -> int:
    with np.errstate(over="ignore"):
        arr = row_buf_np.astype(np.uint64, copy=False).ravel()
        s1 = int(arr.sum(dtype=np.uint64))
        weights = np.arange(1, arr.size + 1, dtype=np.uint64)
        s2 = int((arr * weights).sum(dtype=np.uint64))
    rot = ((s2 << 17) | (s2 >> 47)) & 0xFFFFFFFFFFFFFFFF
    return s1 ^ rot


def run_worker(args):
    if ROOT_DIR not in sys.path:
        sys.path.insert(0, ROOT_DIR)

    import psutil
    import torch
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.tokenizer import RustBPETokenizer

    torch.set_num_threads(args.threads)
    proc = psutil.Process()
    tok = RustBPETokenizer.from_pretrained("gpt2")

    # Baseline RSS right after torch + nanochat + tokenizer init, before dataloader runs
    baseline_rss_bytes = proc.memory_info().rss

    backend = "python" if args.worker == "python" else "rust"
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer=tok,
        B=args.B,
        T=args.T,
        split=args.split,
        tokenizer_threads=args.threads,
        tokenizer_batch_size=args.tok_batch_size,
        device=args.device,
        buffer_size=args.buffer_size,
        data_dir=args.data_dir,
        backend=backend,
        shuffle_seed=args.shuffle_seed,
    )

    checksum = 0
    last_state = None
    t0 = time.perf_counter()
    for _ in range(args.batches):
        x, y, state = next(loader)
        last_state = state
        if args.checksum:
            x_cpu = x.cpu() if x.device.type != "cpu" else x
            y_cpu = y.cpu() if y.device.type != "cpu" else y
            row_buf = torch.cat([x_cpu, y_cpu[:, -1:]], dim=1).numpy()
            digest = _batch_digest_u64(row_buf)
            checksum = ((checksum * 0x9E3779B97F4A7C15) + digest) & 0xFFFFFFFFFFFFFFFF
    elapsed = time.perf_counter() - t0

    mem_info = proc.memory_info()
    # On Linux, psutil exposes rss/vms (not peak_wset); parent wait4() captures true OS peak ru_maxrss.
    peak_wset_bytes = getattr(mem_info, "peak_wset", None)
    total_tokens = args.batches * args.B * args.T

    out = {
        "mode": args.worker,
        "batches": args.batches,
        "B": args.B,
        "T": args.T,
        "total_tokens": total_tokens,
        "elapsed_s": round(elapsed, 6),
        "tok_per_sec": round(total_tokens / max(elapsed, 1e-9), 2),
        "baseline_rss_mb": round(baseline_rss_bytes / (1024 * 1024), 2),
        "checksum": f"{checksum:016x}",
        "state": last_state,
    }
    if peak_wset_bytes is not None:
        out["steady_delta_mb"] = round(max(0, peak_wset_bytes - baseline_rss_bytes) / (1024 * 1024), 2)
    print(json.dumps(out))


def run_child_and_measure(cmd: list[str]) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if sys.platform == "win32":
        stdout, stderr = proc.communicate()
        wall_process_s = time.perf_counter() - t0
        os_metrics = _query_win32_process_metrics(int(proc._handle))
        rc = proc.returncode
    else:
        # Read pipes to EOF before wait4 so we reap the child ourselves and capture ru_maxrss.
        stdout = proc.stdout.read()
        stderr = proc.stderr.read()
        proc.stdout.close()
        proc.stderr.close()
        _, status, rusage = os.wait4(proc.pid, 0)
        wall_process_s = time.perf_counter() - t0
        rc = os.waitstatus_to_exitcode(status)
        proc.returncode = rc
        os_metrics = _query_posix_rusage(rusage)

    if rc != 0:
        raise RuntimeError(
            f"Child command failed (rc={rc}): {' '.join(cmd)}\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )

    payload = json.loads(stdout.strip().splitlines()[-1])
    payload["process_wall_s"] = round(wall_process_s, 4)
    for k, v in os_metrics.items():
        payload[k] = round(v, 3) if v is not None else None
    if "steady_delta_mb" not in payload:
        baseline = payload.get("baseline_rss_mb", 0.0) or 0.0
        payload["steady_delta_mb"] = round(max(0.0, payload["peak_rss_mb"] - baseline), 2)
    if "baseline_rss_mb" not in payload:
        payload["baseline_rss_mb"] = 0.0
    return payload


def run_suite(args):
    if not os.path.exists(RUST_BIN):
        raise FileNotFoundError(f"Standalone Rust binary not found at {RUST_BIN}. Build with cargo build --release.")

    def build_cmd(mode: str, batches: int, checksum: bool) -> list[str]:
        if mode in ("python", "rust-cdylib"):
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--worker", mode,
                "--data-dir", args.data_dir,
                "--split", args.split,
                "--device", args.device,
                "--B", str(args.B),
                "--T", str(args.T),
                "--batches", str(batches),
                "--threads", str(args.threads),
                "--buffer-size", str(args.buffer_size),
                "--tok-batch-size", str(args.tok_batch_size),
                "--shuffle-seed", str(args.shuffle_seed),
            ]
            if checksum:
                cmd.append("--checksum")
            return cmd
        cmd = [
            RUST_BIN,
            "--data-dir", args.data_dir,
            "--tok-blob", args.tok_blob,
            "--split", args.split,
            "--B", str(args.B),
            "--T", str(args.T),
            "--batches", str(batches),
            "--threads", str(args.threads),
            "--buffer-size", str(args.buffer_size),
            "--tok-batch-size", str(args.tok_batch_size),
            "--shuffle-seed", str(args.shuffle_seed),
        ]
        if checksum:
            cmd.append("--checksum")
        return cmd

    modes = ["python", "rust-cdylib", "rust-standalone"]

    # 1. Cross-mode checksum parity check (unbiased: separate from timed benchmark)
    print(f"[1/2] Verifying cross-mode batch checksum parity ({args.checksum_batches} batches)...")
    checksums = {}
    for m in modes:
        res = run_child_and_measure(build_cmd(m, args.checksum_batches, checksum=True))
        checksums[m] = res["checksum"]
        print(f"  {m:16s} checksum={res['checksum']}")
    unique_ck = set(checksums.values())
    assert len(unique_ck) == 1, f"Checksum mismatch across modes: {checksums}"
    print("  PASS: All 3 modes produced identical rolling batch checksum!\n")

    # 2. Clean timed OS-level benchmark (no checksum overhead)
    print(
        f"[2/2] Running OS-level benchmark: B={args.B}, T={args.T}, batches={args.batches} "
        f"({args.batches * args.B * args.T:,} tokens), threads={args.threads}, buffer_size={args.buffer_size}, device={args.device}"
    )
    results = []
    for m in modes:
        res = run_child_and_measure(build_cmd(m, args.batches, checksum=False))
        results.append(res)

    py = results[0]
    py_tps = py["tok_per_sec"]
    py_cpu = py["cpu_total_s"]
    py_delta = py["steady_delta_mb"]

    print("\n| Mode | Loop Wall (s) | Throughput (tok/s) | Speedup | OS CPU Time (s) | CPU Savings | Peak RSS (MB) | Private Commit (MB) | Steady RAM Delta (MB) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        speedup = r["tok_per_sec"] / max(py_tps, 1e-9)
        cpu_save = (1.0 - r["cpu_total_s"] / max(py_cpu, 1e-9)) * 100.0
        priv_str = f"{r['private_mb']:.1f}" if r.get("private_mb") is not None else "N/A"
        print(
            f"| `{r['mode']}` | {r['elapsed_s']:.3f} | {r['tok_per_sec']:,.0f} | {speedup:.2f}x | "
            f"{r['cpu_total_s']:.3f} | {cpu_save:+.1f}% | {r['peak_rss_mb']:.1f} | "
            f"{priv_str} | {r['steady_delta_mb']:.1f} |"
        )
    print(f"\nNote: Python/PyTorch fixed import baseline RSS = {py['baseline_rss_mb']:.1f} MB; "
          f"steady-state dataloader RAM delta reduced from {py_delta:.1f} MB (Python) to "
          f"{results[1]['steady_delta_mb']:.1f} MB (rust-cdylib) / {results[2]['steady_delta_mb']:.1f} MB (rust-standalone).")
    print(json.dumps({"results": results}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Benchmark Python vs Rust nanochat data pipeline")
    parser.add_argument("--worker", type=str, default=None, choices=["python", "rust-cdylib"])
    parser.add_argument("--data-dir", type=str, default=DATA_DIR)
    parser.add_argument("--tok-blob", type=str, default=TOK_BLOB)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--B", type=int, default=8)
    parser.add_argument("--T", type=int, default=512)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--checksum-batches", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--buffer-size", type=int, default=1000)
    parser.add_argument("--tok-batch-size", type=int, default=128)
    parser.add_argument("--shuffle-seed", type=int, default=-1)
    parser.add_argument("--checksum", action="store_true")
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args)
    else:
        run_suite(args)


if __name__ == "__main__":
    main()
