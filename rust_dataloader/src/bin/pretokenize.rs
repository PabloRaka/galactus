//! Offline Stage 1 Pre-Tokenizer CLI for Pattern C.
//! Converts Parquet shards into `.tok.bin` + `.tok.idx` once using pure Rust.

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use nanochat_fastdata::pretok::pretokenize_parquet_dir;

fn parse_arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse::<T>().ok())
        .unwrap_or(default)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let input_dir = parse_arg::<String>(&args, "--input-dir", "data/bench_shards".to_string());
    let output_dir = parse_arg::<String>(&args, "--output-dir", "data/pretok_shards".to_string());
    let tok_blob_path = parse_arg::<String>(
        &args,
        "--tok-blob",
        "data/bench_shards/tokenizer_gpt2.bin".to_string(),
    );
    let threads = parse_arg::<usize>(&args, "--threads", 2);

    let tok_blob = fs::read(&tok_blob_path)
        .map_err(|e| format!("Failed to read tokenizer blob {tok_blob_path}: {e}"))?;

    let t0 = Instant::now();
    let stats = pretokenize_parquet_dir(
        Path::new(&input_dir),
        Path::new(&output_dir),
        &tok_blob,
        threads,
    )?;
    let elapsed = t0.elapsed().as_secs_f64();
    let tok_per_sec = (stats.total_tokens as f64) / elapsed.max(1e-9);

    println!(
        "{{\"stage\":\"pretokenize\",\"shards\":{},\"total_docs\":{},\"total_tokens\":{},\"dtype_bytes\":{},\"input_mb\":{:.2},\"output_mb\":{:.2},\"elapsed_s\":{:.4},\"tok_per_sec\":{:.2}}}",
        stats.num_shards,
        stats.total_docs,
        stats.total_tokens,
        stats.dtype_bytes,
        (stats.input_bytes as f64) / (1024.0 * 1024.0),
        (stats.output_bytes as f64) / (1024.0 * 1024.0),
        elapsed,
        tok_per_sec
    );
    Ok(())
}
