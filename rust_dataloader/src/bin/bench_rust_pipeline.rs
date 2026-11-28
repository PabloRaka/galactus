//! Standalone pure-Rust benchmark binary for the nanochat data pipeline.
//! Measures Parquet streaming + parallel BPE + (optional) shuffle + best-fit packing
//! with zero Python/PyTorch overhead.

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nanochat_fastdata::RustDataLoader;

fn list_parquet_shards(dir: &Path, split: &str) -> Result<Vec<PathBuf>, String> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("Failed to read {}: {e}", dir.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().and_then(|e| e.to_str()) == Some("parquet")
                && !p.to_string_lossy().ends_with(".tmp")
        })
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Err(format!("No parquet shards found in {}", dir.display()));
    }
    if split == "val" {
        Ok(vec![paths.pop().unwrap()])
    } else {
        if paths.len() > 1 {
            paths.pop();
        }
        Ok(paths)
    }
}

#[inline]
fn batch_digest(row_buf: &[i64]) -> u64 {
    let mut s1 = 0u64;
    let mut s2 = 0u64;
    for (idx, &val) in row_buf.iter().enumerate() {
        let v = val as u64;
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

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let data_dir = parse_arg::<String>(&args, "--data-dir", "data/bench_shards".to_string());
    let tok_blob_path = parse_arg::<String>(
        &args,
        "--tok-blob",
        "data/bench_shards/tokenizer_gpt2.bin".to_string(),
    );
    let split = parse_arg::<String>(&args, "--split", "train".to_string());
    let b = parse_arg::<usize>(&args, "--B", 8);
    let t = parse_arg::<usize>(&args, "--T", 512);
    let batches = parse_arg::<usize>(&args, "--batches", 100);
    let threads = parse_arg::<usize>(&args, "--threads", 4);
    let buffer_size = parse_arg::<usize>(&args, "--buffer-size", 1000);
    let tok_batch_size = parse_arg::<usize>(&args, "--tok-batch-size", 128);
    let shuffle_seed = parse_arg::<i64>(&args, "--shuffle-seed", -1);
    let compute_checksum = args.iter().any(|a| a == "--checksum");

    let parquet_paths = list_parquet_shards(Path::new(&data_dir), &split)?;
    let tok_blob = fs::read(&tok_blob_path)
        .map_err(|e| format!("Failed to read tokenizer blob {tok_blob_path}: {e}"))?;

    let mut loader = RustDataLoader::new(
        parquet_paths,
        &tok_blob,
        b,
        t,
        0,
        1,
        0,
        None,
        1,
        tok_batch_size,
        buffer_size,
        threads,
        shuffle_seed,
    )?;

    let mut row_buf = vec![0i64; b * (t + 1)];
    let mut checksum: u64 = 0;

    let t0 = Instant::now();
    for _step in 0..batches {
        let _state = loader.fill_next_batch(&mut row_buf)?;
        black_box(row_buf[0]);
        if compute_checksum {
            checksum = checksum
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(batch_digest(&row_buf));
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let total_tokens = batches * b * t;
    let tok_per_sec = (total_tokens as f64) / elapsed.max(1e-9);

    println!(
        "{{\"mode\":\"rust-standalone\",\"batches\":{batches},\"B\":{b},\"T\":{t},\"total_tokens\":{total_tokens},\"elapsed_s\":{elapsed:.6},\"tok_per_sec\":{tok_per_sec:.2},\"checksum\":\"{checksum:016x}\"}}"
    );
    Ok(())
}
