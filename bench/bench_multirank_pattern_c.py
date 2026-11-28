"""
Multi-GPU-Ready Pattern C Benchmark Suite:
  Part 1: Single-rank 4-way benchmark (python vs rust-live-cdylib vs pattern-c-trainer vs pattern-c-standalone)
          with P50/P95/P99 latency, OS CPU time, VmHWM, RssAnon, RssFile, and PSS.
  Part 2: Concurrent 4-rank DDP simulation measuring aggregate PSS (shared mmap vs 4x Python heap)
          and worst-rank P99 straggler latency.
  Part 3: 20-step nanochat.gpt.GPT CUDA training loop comparing python vs pattern-c-trainer.
"""

import argparse
import ctypes
import ctypes.wintypes as wintypes
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

BENCH_SHARDS_DIR = os.path.join(ROOT_DIR, "data", "bench_shards")
PRETOK_SHARDS_DIR = os.path.join(ROOT_DIR, "data", "pretok_shards")


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, round((len(sorted_vals) - 1) * q))
    return sorted_vals[idx]


def _read_linux_proc_mem() -> dict:
    if sys.platform != "linux":
        return {"vm_hwm_mb": None, "rss_anon_mb": None, "rss_file_mb": None, "pss_mb": None}

    vm_hwm = rss_anon = rss_file = None
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                k, v = parts[0], parts[1]
                if k == "VmHWM:":
                    vm_hwm = int(v) / 1024.0
                elif k == "RssAnon:":
                    rss_anon = int(v) / 1024.0
                elif k == "RssFile:":
                    rss_file = int(v) / 1024.0

    pss = None
    if os.path.exists("/proc/self/smaps_rollup"):
        with open("/proc/self/smaps_rollup", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Pss:"):
                    pss = int(line.split()[1]) / 1024.0
                    break
    return {
        "vm_hwm_mb": round(vm_hwm, 2) if vm_hwm is not None else None,
        "rss_anon_mb": round(rss_anon, 2) if rss_anon is not None else None,
        "rss_file_mb": round(rss_file, 2) if rss_file is not None else None,
        "pss_mb": round(pss, 2) if pss is not None else None,
    }


def _wait_barrier(barrier_file: str, rank: int, world_size: int, tag: str) -> None:
    if not barrier_file or world_size <= 1:
        return
    with open(f"{barrier_file}.{tag}.rank{rank}", "w") as f:
        f.write("1")
    go_path = f"{barrier_file}.{tag}.go"
    while not os.path.exists(go_path):
        time.sleep(0.002)


def run_worker(args):
    import torch

    torch.set_num_threads(args.threads)
    if args.world_size > 1:
        os.environ["RANK"] = str(args.rank)
        os.environ["LOCAL_RANK"] = str(args.rank)
        os.environ["WORLD_SIZE"] = str(args.world_size)

    if args.worker in ("python", "rust-live-cdylib"):
        from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
        from nanochat.tokenizer import RustBPETokenizer

        tok = RustBPETokenizer.from_pretrained("gpt2")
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
    elif args.worker == "pattern-c-trainer":
        from nanochat.fast_dataloader import PretokDataLoader

        # Explicitly verify zero Python data-library bloat in the GPU trainer process
        assert "pyarrow" not in sys.modules, "pyarrow must not be imported in Pattern C trainer"
        assert "tiktoken" not in sys.modules, "tiktoken must not be imported in Pattern C trainer"
        assert "rustbpe" not in sys.modules, "rustbpe must not be imported in Pattern C trainer"

        loader = PretokDataLoader(
            pretok_dir=args.pretok_dir,
            B=args.B,
            T=args.T,
            split=args.split,
            device=args.device,
            ddp_rank=args.rank,
            ddp_world_size=args.world_size,
            refill_batch_size=args.tok_batch_size,
            buffer_size=args.buffer_size,
            shuffle_seed=args.shuffle_seed,
            dtype=torch.int32,
        )
    else:
        raise ValueError(f"Unknown worker: {args.worker}")

    _wait_barrier(args.barrier_file, args.rank, args.world_size, "start")

    latencies_ms = []
    t0 = time.perf_counter()
    for _ in range(args.batches):
        bt0 = time.perf_counter()
        _x, _y, _st = next(loader)
        latencies_ms.append((time.perf_counter() - bt0) * 1000.0)
    elapsed = time.perf_counter() - t0

    # Hold all concurrent rank processes alive briefly so /proc/self/smaps_rollup PSS reflects true shared memory.
    _wait_barrier(args.barrier_file, args.rank, args.world_size, "mem")
    mem = _read_linux_proc_mem()

    if hasattr(loader, "close"):
        loader.close()

    latencies_ms.sort()
    total_tokens = args.batches * args.B * args.T
    out = {
        "mode": args.worker,
        "rank": args.rank,
        "batches": args.batches,
        "B": args.B,
        "T": args.T,
        "total_tokens": total_tokens,
        "elapsed_s": round(elapsed, 6),
        "tok_per_sec": round(total_tokens / max(elapsed, 1e-9), 2),
        "p50_ms": round(_percentile(latencies_ms, 0.50), 3),
        "p95_ms": round(_percentile(latencies_ms, 0.95), 3),
        "p99_ms": round(_percentile(latencies_ms, 0.99), 3),
        **mem,
    }
    print(json.dumps(out))


# -----------------------------------------------------------------------------
# Child Process Orchestration + OS Metrics

def _query_os_rusage(proc) -> dict:
    if sys.platform == "win32":
        stdout, stderr = proc.communicate()
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        class FILETIME(ctypes.Structure):
            _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(proc._handle)), ctypes.byref(pmc), pmc.cb)
        fc, fe, fk, fu = FILETIME(), FILETIME(), FILETIME(), FILETIME()
        kernel32.GetProcessTimes(wintypes.HANDLE(int(proc._handle)), ctypes.byref(fc), ctypes.byref(fe), ctypes.byref(fk), ctypes.byref(fu))
        cpu_s = (((fu.dwHighDateTime << 32) | fu.dwLowDateTime) + ((fk.dwHighDateTime << 32) | fk.dwLowDateTime)) * 1e-7
        return proc.returncode, stdout, stderr, {"peak_rss_mb": round(pmc.PeakWorkingSetSize / (1024 * 1024), 2), "cpu_total_s": round(cpu_s, 3)}

    stdout = proc.stdout.read()
    stderr = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()
    _, status, rusage = os.wait4(proc.pid, 0)
    rc = os.waitstatus_to_exitcode(status)
    rss_div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return rc, stdout, stderr, {
        "peak_rss_mb": round(float(rusage.ru_maxrss) / rss_div, 2),
        "cpu_total_s": round(float(rusage.ru_utime + rusage.ru_stime), 3),
    }


def _build_cmd(mode: str, args, rank: int = 0, world_size: int = 1, barrier_file: str = "") -> list[str]:
    if mode in ("python", "rust-live-cdylib", "pattern-c-trainer"):
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker", mode,
            "--data-dir", args.data_dir,
            "--pretok-dir", args.pretok_dir,
            "--split", args.split,
            "--device", args.device,
            "--B", str(args.B),
            "--T", str(args.T),
            "--batches", str(args.batches),
            "--threads", str(args.threads),
            "--buffer-size", str(args.buffer_size),
            "--tok-batch-size", str(args.tok_batch_size),
            "--shuffle-seed", str(args.shuffle_seed),
            "--rank", str(rank),
            "--world-size", str(world_size),
        ]
        if barrier_file:
            cmd.extend(["--barrier-file", barrier_file])
        return cmd

    rust_exe_name = "bench_pretok_pipeline.exe" if sys.platform == "win32" else "bench_pretok_pipeline"
    rust_exe = os.path.join(ROOT_DIR, "rust_dataloader", "target", "release", rust_exe_name)
    cmd = [
        rust_exe,
        "--pretok-dir", args.pretok_dir,
        "--split", args.split,
        "--B", str(args.B),
        "--T", str(args.T),
        "--batches", str(args.batches),
        "--buffer-size", str(args.buffer_size),
        "--refill-batch-size", str(args.tok_batch_size),
        "--shuffle-seed", str(args.shuffle_seed),
        "--ddp-rank", str(rank),
        "--ddp-world-size", str(world_size),
    ]
    if barrier_file:
        cmd.extend(["--barrier-file", barrier_file])
    return cmd


def run_single_rank_suite(args):
    modes = ["python", "rust-live-cdylib", "pattern-c-trainer", "pattern-c-standalone"]
    results = []
    for mode in modes:
        proc = subprocess.Popen(
            _build_cmd(mode, args),
            cwd=ROOT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        rc, stdout, stderr, os_m = _query_os_rusage(proc)
        if rc != 0:
            raise RuntimeError(f"Mode {mode} failed (rc={rc}):\n{stderr}\n{stdout}")
        row = json.loads(stdout.strip().splitlines()[-1])
        row.update(os_m)
        results.append(row)

    py = results[0]
    py_tps = max(py["tok_per_sec"], 1e-9)
    py_cpu = max(py["cpu_total_s"], 1e-9)

    print(f"\n=== Part 1: Single-Rank 4-Way Benchmark (B={args.B}, T={args.T}, batches={args.batches}, device={args.device}) ===")
    print("| Mode | Wall (s) | tok/s | Speedup | P50 (ms) | P99 (ms) | OS CPU (s) | CPU Red. | Peak RSS (MB) | RssAnon (MB) | RssFile (MB) | PSS (MB) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        sp = r["tok_per_sec"] / py_tps
        cr = (1.0 - r["cpu_total_s"] / py_cpu) * 100.0
        fmt = lambda k: f"{r[k]:.1f}" if r.get(k) is not None else "N/A"
        print(
            f"| `{r['mode']}` | {r['elapsed_s']:.3f} | {r['tok_per_sec']:,.0f} | {sp:.2f}x | "
            f"{r['p50_ms']:.3f} | {r['p99_ms']:.3f} | {r['cpu_total_s']:.3f} | {cr:+.1f}% | "
            f"{r['peak_rss_mb']:.1f} | {fmt('rss_anon_mb')} | {fmt('rss_file_mb')} | {fmt('pss_mb')} |"
        )


def run_multirank_ddp_simulation(args):
    world_size = args.ddp_sim_ranks
    modes = ["python", "pattern-c-trainer", "pattern-c-standalone"]
    print(f"\n=== Part 2: Concurrent {world_size}-Rank DDP Simulation (B={args.B}/rank, T={args.T}, {args.batches} batches/rank, shuffle_seed=42) ===")
    print("| Mode (4x Concurrent Ranks) | Node Wall (s) | Agg tok/s | Worst-Rank P99 (ms) | Total Node CPU (s) | Sum PSS (MB) | Sum RssAnon (MB) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

    sim_args = argparse.Namespace(**vars(args))
    sim_args.shuffle_seed = 42

    for mode in modes:
        with tempfile.TemporaryDirectory() as tmpdir:
            barrier = os.path.join(tmpdir, "sync")
            procs = [
                subprocess.Popen(
                    _build_cmd(mode, sim_args, rank=r, world_size=world_size, barrier_file=barrier),
                    cwd=ROOT_DIR,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for r in range(world_size)
            ]
            # Wait for all ranks to finish initialization before starting timed loop
            while not all(os.path.exists(f"{barrier}.start.rank{r}") for r in range(world_size)):
                time.sleep(0.005)
            with open(f"{barrier}.start.go", "w") as f:
                f.write("go")

            # Wait for all ranks to finish batch loop before reading concurrent smaps_rollup PSS
            while not all(os.path.exists(f"{barrier}.mem.rank{r}") for r in range(world_size)):
                time.sleep(0.01)
            with open(f"{barrier}.mem.go", "w") as f:
                f.write("go")

            rows = []
            for r, p in enumerate(procs):
                rc, stdout, stderr, os_m = _query_os_rusage(p)
                if rc != 0:
                    raise RuntimeError(f"DDP sim {mode} rank {r} failed (rc={rc}):\n{stderr}\n{stdout}")
                row = json.loads(stdout.strip().splitlines()[-1])
                row.update(os_m)
                rows.append(row)

            node_wall = max(r["elapsed_s"] for r in rows)
            agg_tps = sum(r["total_tokens"] for r in rows) / max(node_wall, 1e-9)
            worst_p99 = max(r["p99_ms"] for r in rows)
            sum_cpu = sum(r["cpu_total_s"] for r in rows)
            sum_pss = sum(r["pss_mb"] for r in rows if r.get("pss_mb") is not None)
            sum_anon = sum(r["rss_anon_mb"] for r in rows if r.get("rss_anon_mb") is not None)
            print(
                f"| `{mode}` | {node_wall:.3f} | {agg_tps:,.0f} | {worst_p99:.3f} | "
                f"{sum_cpu:.3f} | {sum_pss:.1f} | {sum_anon:.1f} |"
            )


def run_gpt_training_comparison(args):
    import torch
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.fast_dataloader import PretokDataLoader
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import RustBPETokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = RustBPETokenizer.from_pretrained("gpt2")
    cfg = GPTConfig(
        sequence_len=args.T,
        vocab_size=tok.get_vocab_size(),
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=128,
        window_pattern="L",
    )

    steps = 20
    print(f"\n=== Part 3: {steps}-Step nanochat.gpt.GPT Training Loop ({device}, B=4, T={args.T}, buffer_size={args.buffer_size}) ===")
    print("| Mode | Avg Step (ms) | Data Fetch P50 (ms) | Data Fetch P99 (ms) | Final Loss |")
    print("| :--- | ---: | ---: | ---: | ---: |")

    for mode in ("python", "pattern-c-trainer"):
        torch.manual_seed(42)
        model = GPT(cfg).to(device)
        model.init_weights()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

        if mode == "python":
            loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
                tokenizer=tok,
                B=4,
                T=args.T,
                split="train",
                tokenizer_threads=args.threads,
                tokenizer_batch_size=args.tok_batch_size,
                device=device,
                buffer_size=args.buffer_size,
                data_dir=args.data_dir,
                backend="python",
            )
        else:
            loader = PretokDataLoader(
                pretok_dir=args.pretok_dir,
                B=4,
                T=args.T,
                split="train",
                device=device,
                refill_batch_size=args.tok_batch_size,
                buffer_size=args.buffer_size,
                shuffle_seed=-1,
                dtype=torch.int32,
            )

        fetch_ms = []
        step_ms = []
        last_loss = 0.0
        try:
            for _ in range(steps):
                if device == "cuda":
                    torch.cuda.synchronize()
                st0 = time.perf_counter()
                ft0 = time.perf_counter()
                x, y, _ = next(loader)
                fetch_ms.append((time.perf_counter() - ft0) * 1000.0)
                opt.zero_grad(set_to_none=True)
                loss = model(x, targets=y)
                loss.backward()
                opt.step()
                if device == "cuda":
                    torch.cuda.synchronize()
                step_ms.append((time.perf_counter() - st0) * 1000.0)
                last_loss = loss.item()
        finally:
            if hasattr(loader, "close"):
                loader.close()

        fetch_ms.sort()
        print(
            f"| `{mode}` | {sum(step_ms)/len(step_ms):.2f} | "
            f"{_percentile(fetch_ms, 0.50):.3f} | {_percentile(fetch_ms, 0.99):.3f} | {last_loss:.4f} |"
        )


def main():
    parser = argparse.ArgumentParser(description="Multi-GPU-Ready Pattern C Benchmark")
    parser.add_argument("--worker", choices=["python", "rust-live-cdylib", "pattern-c-trainer"], default=None)
    parser.add_argument("--data-dir", default=BENCH_SHARDS_DIR)
    parser.add_argument("--pretok-dir", default=PRETOK_SHARDS_DIR)
    parser.add_argument("--split", default="train")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--B", type=int, default=8)
    parser.add_argument("--T", type=int, default=512)
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--buffer-size", type=int, default=1000)
    parser.add_argument("--tok-batch-size", type=int, default=128)
    parser.add_argument("--shuffle-seed", type=int, default=-1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--ddp-sim-ranks", type=int, default=4)
    parser.add_argument("--barrier-file", default="")
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args)
        return

    run_single_rank_suite(args)
    run_multirank_ddp_simulation(args)
    run_gpt_training_comparison(args)


if __name__ == "__main__":
    main()
