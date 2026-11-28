//! Pure-Rust Stage 2 benchmark binary for Pattern C (`.tok.bin + .tok.idx`).
//! Reports throughput, P50/P95/P99 per-batch latency, rolling checksum, and Linux `/proc/self` RAM breakdown.

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use nanochat_fastdata::pretok::PretokDataLoader;

#[inline]
fn batch_digest_i32(row_buf: &[i32]) -> u64 {
    let mut s1 = 0u64;
    let mut s2 = 0u64;
    for (idx, &val) in row_buf.iter().enumerate() {
        let v = val as i64 as u64;
        s1 = s1.wrapping_add(v);
        s2 = s2.wrapping_add(((idx as u64) + 1).wrapping_mul(v));
    }
    s1 ^ s2.rotate_left(17)
}

fn parse_arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse::<T>().ok())
        .unwrap_or(default)
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(target_os = "linux")]
fn read_linux_proc_mem() -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
    let mut vm_hwm = None;
    let mut rss_anon = None;
    let mut rss_file = None;
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            let mut parts = line.split_whitespace();
            if let (Some(k), Some(val)) = (parts.next(), parts.next()) {
                if let Ok(kb) = val.parse::<f64>() {
                    match k {
                        "VmHWM:" => vm_hwm = Some(kb / 1024.0),
                        "RssAnon:" => rss_anon = Some(kb / 1024.0),
                        "RssFile:" => rss_file = Some(kb / 1024.0),
                        _ => {}
                    }
                }
            }
        }
    }
    let mut pss = None;
    if let Ok(smaps) = fs::read_to_string("/proc/self/smaps_rollup") {
        for line in smaps.lines() {
            if line.starts_with("Pss:") {
                if let Some(kb) = line.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()) {
                    pss = Some(kb / 1024.0);
                    break;
                }
            }
        }
    }
    (vm_hwm, rss_anon, rss_file, pss)
}

#[cfg(not(target_os = "linux"))]
fn read_linux_proc_mem() -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
    (None, None, None, None)
}

fn wait_for_barrier(barrier_file: &str, rank: usize, world_size: usize, tag: &str) {
    if barrier_file.is_empty() || world_size <= 1 {
        return;
    }
    let marker = format!("{barrier_file}.{tag}.rank{rank}");
    let _ = fs::write(&marker, b"1");
    let go_file = format!("{barrier_file}.{tag}.go");
    while !Path::new(&go_file).exists() {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let pretok_dir = parse_arg::<String>(&args, "--pretok-dir", "data/pretok_shards".to_string());
    let split = parse_arg::<String>(&args, "--split", "train".to_string());
    let b = parse_arg::<usize>(&args, "--B", 8);
    let t = parse_arg::<usize>(&args, "--T", 512);
    let batches = parse_arg::<usize>(&args, "--batches", 200);
    let buffer_size = parse_arg::<usize>(&args, "--buffer-size", 1000);
    let refill_batch_size = parse_arg::<usize>(&args, "--refill-batch-size", 128);
    let shuffle_seed = parse_arg::<i64>(&args, "--shuffle-seed", -1);
    let ddp_rank = parse_arg::<usize>(&args, "--ddp-rank", 0);
    let ddp_world_size = parse_arg::<usize>(&args, "--ddp-world-size", 1);
    let barrier_file = parse_arg::<String>(&args, "--barrier-file", String::new());
    let compute_checksum = args.iter().any(|a| a == "--checksum");

    let mut loader = PretokDataLoader::new(
        Path::new(&pretok_dir),
        split == "val",
        b,
        t,
        ddp_rank,
        ddp_world_size,
        0,
        1,
        refill_batch_size,
        buffer_size,
        shuffle_seed,
    )?;

    let mut row_buf = vec![0i32; b * (t + 1)];
    let mut latencies_ms = Vec::with_capacity(batches);
    let mut checksum: u64 = 0;

    wait_for_barrier(&barrier_file, ddp_rank, ddp_world_size, "start");

    let t0 = Instant::now();
    for _ in 0..batches {
        let bt0 = Instant::now();
        let _st = loader.fill_next_batch_i32(&mut row_buf)?;
        latencies_ms.push(bt0.elapsed().as_secs_f64() * 1000.0);
        black_box(row_buf[0]);
        if compute_checksum {
            checksum = checksum
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(batch_digest_i32(&row_buf));
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let total_tokens = batches * b * t;
    let tok_per_sec = (total_tokens as f64) / elapsed.max(1e-9);

    latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50_ms = percentile(&latencies_ms, 0.50);
    let p95_ms = percentile(&latencies_ms, 0.95);
    let p99_ms = percentile(&latencies_ms, 0.99);

    wait_for_barrier(&barrier_file, ddp_rank, ddp_world_size, "mem");
    let (vm_hwm, rss_anon, rss_file, pss) = read_linux_proc_mem();
    let fmt_opt = |o: Option<f64>| match o {
        Some(v) => format!("{v:.2}"),
        None => "null".to_string(),
    };

    println!(
        "{{\"mode\":\"pattern-c-standalone\",\"rank\":{},\"batches\":{},\"B\":{},\"T\":{},\"total_tokens\":{},\"elapsed_s\":{:.6},\"tok_per_sec\":{:.2},\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"p99_ms\":{:.3},\"checksum\":\"{:016x}\",\"vm_hwm_mb\":{},\"rss_anon_mb\":{},\"rss_file_mb\":{},\"pss_mb\":{}}}",
        ddp_rank,
        batches,
        b,
        t,
        total_tokens,
        elapsed,
        tok_per_sec,
        p50_ms,
        p95_ms,
        p99_ms,
        checksum,
        fmt_opt(vm_hwm),
        fmt_opt(rss_anon),
        fmt_opt(rss_file),
        fmt_opt(pss)
    );
    Ok(())
}
