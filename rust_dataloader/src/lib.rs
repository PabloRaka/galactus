//! High-efficiency Rust data pipeline for nanochat pretraining.
//!
//! Replaces Python's per-batch Parquet reading, BPE tokenization, shuffling, and
//! BOS-aligned best-fit cropping with a single zero-copy FFI call per `(B, T)` batch.

use std::collections::BTreeMap;
use std::fs::File;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::slice;

use arrow_array::{Array, LargeStringArray, StringArray, StringViewArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use rustc_hash::FxHashMap;
use tiktoken_rs::{CoreBPE, Rank};

pub mod pretok;

const TOKENIZER_MAGIC: &[u8; 4] = b"NCTK";

/// Deterministic SplitMix64 PRNG for reproducible epoch/row-group/document shuffling.
#[derive(Clone, Debug)]
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

struct CursorReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> CursorReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "Tokenizer blob offset overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "Unexpected EOF in tokenizer blob at offset {} (need {} bytes, have {})",
                self.pos,
                len,
                self.data.len().saturating_sub(self.pos)
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

/// Parses the binary tokenizer blob serialized by Python `_serialize_tokenizer_for_rust`.
pub fn parse_tokenizer_blob(bytes: &[u8]) -> Result<(CoreBPE, u32), String> {
    let mut reader = CursorReader::new(bytes);
    let magic = reader.read_bytes(4)?;
    if magic != TOKENIZER_MAGIC {
        return Err(format!("Invalid tokenizer magic: {:?}", magic));
    }

    let bos_token_id = reader.read_u32()?;
    let pat_len = reader.read_u32()? as usize;
    let pat_bytes = reader.read_bytes(pat_len)?;
    let pattern =
        std::str::from_utf8(pat_bytes).map_err(|e| format!("Invalid pattern UTF-8: {e}"))?;

    let num_ranks = reader.read_u32()? as usize;
    let mut encoder: FxHashMap<Vec<u8>, Rank> =
        FxHashMap::with_capacity_and_hasher(num_ranks, Default::default());
    for _ in 0..num_ranks {
        let key_len = reader.read_u32()? as usize;
        let key = reader.read_bytes(key_len)?.to_vec();
        let rank = reader.read_u32()?;
        encoder.insert(key, rank);
    }

    let num_special = reader.read_u32()? as usize;
    let mut special_tokens: FxHashMap<String, Rank> =
        FxHashMap::with_capacity_and_hasher(num_special, Default::default());
    for _ in 0..num_special {
        let key_len = reader.read_u32()? as usize;
        let key_bytes = reader.read_bytes(key_len)?;
        let key = std::str::from_utf8(key_bytes)
            .map_err(|e| format!("Invalid special token UTF-8: {e}"))?
            .to_owned();
        let rank = reader.read_u32()?;
        special_tokens.insert(key, rank);
    }

    let bpe = CoreBPE::new(encoder, special_tokens, pattern)
        .map_err(|e| format!("Failed to construct CoreBPE: {e}"))?;
    Ok((bpe, bos_token_id))
}

#[inline]
pub(crate) fn read_parquet_num_row_groups(path: &PathBuf) -> Result<usize, String> {
    let file =
        File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("Failed to read parquet metadata {}: {e}", path.display()))?;
    Ok(builder.metadata().num_row_groups())
}

#[inline]
pub(crate) fn read_parquet_row_group_texts(path: &PathBuf, rg_idx: usize) -> Result<Vec<String>, String> {
    let file =
        File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("Failed to open parquet reader {}: {e}", path.display()))?;
    let mask = ProjectionMask::columns(builder.parquet_schema(), ["text"]);
    let reader = builder
        .with_row_groups(vec![rg_idx])
        .with_projection(mask)
        .with_batch_size(65_536)
        .build()
        .map_err(|e| format!("Failed to build parquet batch reader: {e}"))?;

    let mut texts = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|e| format!("Parquet read error: {e}"))?;
        let col_idx = batch
            .schema()
            .index_of("text")
            .map_err(|e| format!("Missing 'text' column in parquet: {e}"))?;
        let col = batch.column(col_idx);
        texts.reserve(col.len());
        if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
            for i in 0..arr.len() {
                if !arr.is_null(i) {
                    texts.push(arr.value(i).to_owned());
                }
            }
        } else if let Some(arr) = col.as_any().downcast_ref::<LargeStringArray>() {
            for i in 0..arr.len() {
                if !arr.is_null(i) {
                    texts.push(arr.value(i).to_owned());
                }
            }
        } else if let Some(arr) = col.as_any().downcast_ref::<StringViewArray>() {
            for i in 0..arr.len() {
                if !arr.is_null(i) {
                    texts.push(arr.value(i).to_owned());
                }
            }
        } else {
            return Err(format!("Unsupported Arrow column type for 'text': {:?}", col.data_type()));
        }
    }
    Ok(texts)
}

/// Streams document batches from Parquet files with exact resume and optional deterministic shuffle.
struct ParquetDocStream {
    parquet_paths: Vec<PathBuf>,
    ddp_rank: usize,
    ddp_world_size: usize,
    tokenizer_batch_size: usize,
    resume_pq_idx: usize,
    resume_rg_idx: Option<usize>,
    epoch: usize,
    first_pass: bool,
    shuffle_seed: i64,

    // Active iteration state
    file_order: Vec<usize>,
    file_cursor: usize,
    rg_order: Vec<usize>,
    rg_cursor: usize,
    current_pq_idx: usize,
    current_rg_idx: usize,
    current_docs: Vec<String>,
    doc_cursor: usize,
}

impl ParquetDocStream {
    fn new(
        parquet_paths: Vec<PathBuf>,
        ddp_rank: usize,
        ddp_world_size: usize,
        tokenizer_batch_size: usize,
        resume_pq_idx: usize,
        resume_rg_idx: Option<usize>,
        resume_epoch: usize,
        shuffle_seed: i64,
    ) -> Result<Self, String> {
        if parquet_paths.is_empty() {
            return Err("No parquet files provided".to_string());
        }
        if ddp_world_size == 0 || ddp_rank >= ddp_world_size {
            return Err(format!(
                "Invalid DDP config: rank={ddp_rank}, world_size={ddp_world_size}"
            ));
        }
        if tokenizer_batch_size == 0 {
            return Err("tokenizer_batch_size must be > 0".to_string());
        }

        let mut stream = Self {
            parquet_paths,
            ddp_rank,
            ddp_world_size,
            tokenizer_batch_size,
            resume_pq_idx,
            resume_rg_idx,
            epoch: resume_epoch,
            first_pass: true,
            shuffle_seed,
            file_order: Vec::new(),
            file_cursor: 0,
            rg_order: Vec::new(),
            rg_cursor: 0,
            current_pq_idx: 0,
            current_rg_idx: 0,
            current_docs: Vec::new(),
            doc_cursor: 0,
        };
        stream.init_epoch_file_order();
        Ok(stream)
    }

    fn epoch_rng(&self, salt: u64) -> SplitMix64 {
        let base = (self.shuffle_seed as u64)
            ^ (self.epoch as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ salt;
        SplitMix64::new(base)
    }

    fn init_epoch_file_order(&mut self) {
        if self.shuffle_seed < 0 {
            let start_pq = if self.first_pass { self.resume_pq_idx } else { 0 };
            self.file_order = (start_pq..self.parquet_paths.len()).collect();
        } else {
            let mut order: Vec<usize> = (0..self.parquet_paths.len()).collect();
            let mut rng = self.epoch_rng(0x1234_5678);
            rng.shuffle(&mut order);
            if self.first_pass && self.resume_pq_idx > 0 && self.resume_pq_idx < order.len() {
                order.drain(0..self.resume_pq_idx);
            }
            self.file_order = order;
        }
        self.file_cursor = 0;
        self.rg_order.clear();
        self.rg_cursor = 0;
    }

    fn load_next_row_group(&mut self) -> Result<(), String> {
        loop {
            while self.rg_cursor >= self.rg_order.len() {
                if self.file_cursor >= self.file_order.len() {
                    self.first_pass = false;
                    self.epoch += 1;
                    self.init_epoch_file_order();
                    continue;
                }

                let pq_idx = self.file_order[self.file_cursor];
                self.file_cursor += 1;
                let num_rgs = read_parquet_num_row_groups(&self.parquet_paths[pq_idx])?;

                let mut rgs: Vec<usize> = if self.shuffle_seed < 0
                    && self.first_pass
                    && self.resume_rg_idx.is_some()
                    && pq_idx == self.resume_pq_idx
                {
                    let resume_rg = self.resume_rg_idx.take().unwrap();
                    let base_idx = (resume_rg / self.ddp_world_size) + 1;
                    let start_rg = base_idx * self.ddp_world_size + self.ddp_rank;
                    if start_rg >= num_rgs {
                        continue;
                    }
                    (start_rg..num_rgs).step_by(self.ddp_world_size).collect()
                } else {
                    (self.ddp_rank..num_rgs)
                        .step_by(self.ddp_world_size)
                        .collect()
                };

                if self.shuffle_seed >= 0 && !rgs.is_empty() {
                    let mut rng = self.epoch_rng((pq_idx as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
                    rng.shuffle(&mut rgs);
                }

                self.current_pq_idx = pq_idx;
                self.rg_order = rgs;
                self.rg_cursor = 0;
            }

            let rg_idx = self.rg_order[self.rg_cursor];
            self.rg_cursor += 1;
            self.current_rg_idx = rg_idx;

            let mut texts =
                read_parquet_row_group_texts(&self.parquet_paths[self.current_pq_idx], rg_idx)?;
            if texts.is_empty() {
                continue;
            }
            if self.shuffle_seed >= 0 {
                let salt = ((self.current_pq_idx as u64) << 32) ^ (rg_idx as u64);
                let mut rng = self.epoch_rng(salt);
                rng.shuffle(&mut texts);
            }
            self.current_docs = texts;
            self.doc_cursor = 0;
            return Ok(());
        }
    }

    /// Returns `(batch_slice_len, pq_idx, rg_idx, epoch)` after slicing from `self.current_docs`.
    fn next_batch(&mut self) -> Result<(Vec<String>, usize, usize, usize), String> {
        while self.doc_cursor >= self.current_docs.len() {
            self.load_next_row_group()?;
        }
        let end = (self.doc_cursor + self.tokenizer_batch_size).min(self.current_docs.len());
        let batch = self.current_docs[self.doc_cursor..end].to_vec();
        self.doc_cursor = end;
        Ok((
            batch,
            self.current_pq_idx,
            self.current_rg_idx,
            self.epoch,
        ))
    }
}

/// Complete Rust data loader replicating nanochat's BOS-aligned best-fit cropping.
pub struct RustDataLoader {
    bpe: CoreBPE,
    bos_token_id: u32,
    pool: ThreadPool,
    stream: ParquetDocStream,
    b: usize,
    t: usize,
    buffer_size: usize,
    doc_buffer: BTreeMap<(usize, u64), Vec<u32>>,
    next_seq_id: u64,
    pq_idx: usize,
    rg_idx: usize,
    epoch: usize,
}

impl RustDataLoader {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        parquet_paths: Vec<PathBuf>,
        tok_blob: &[u8],
        b: usize,
        t: usize,
        ddp_rank: usize,
        ddp_world_size: usize,
        resume_pq_idx: usize,
        resume_rg_idx: Option<usize>,
        resume_epoch: usize,
        tokenizer_batch_size: usize,
        buffer_size: usize,
        num_threads: usize,
        shuffle_seed: i64,
    ) -> Result<Self, String> {
        if b == 0 || t == 0 || buffer_size == 0 {
            return Err("B, T, and buffer_size must all be > 0".to_string());
        }
        let (bpe, bos_token_id) = parse_tokenizer_blob(tok_blob)?;
        let thread_count = num_threads.max(1);
        let pool = ThreadPoolBuilder::new()
            .num_threads(thread_count)
            .build()
            .map_err(|e| format!("Failed to build rayon thread pool: {e}"))?;
        let stream = ParquetDocStream::new(
            parquet_paths,
            ddp_rank,
            ddp_world_size,
            tokenizer_batch_size,
            resume_pq_idx,
            resume_rg_idx,
            resume_epoch,
            shuffle_seed,
        )?;
        Ok(Self {
            bpe,
            bos_token_id,
            pool,
            stream,
            b,
            t,
            buffer_size,
            doc_buffer: BTreeMap::new(),
            next_seq_id: 0,
            pq_idx: 0,
            rg_idx: 0,
            epoch: 1,
        })
    }

    fn refill_buffer(&mut self) -> Result<(), String> {
        let (doc_batch, pq_idx, rg_idx, epoch) = self.stream.next_batch()?;
        self.pq_idx = pq_idx;
        self.rg_idx = rg_idx;
        self.epoch = epoch;

        let bpe = &self.bpe;
        let bos = self.bos_token_id;
        let tokenized: Vec<Vec<u32>> = self.pool.install(|| {
            doc_batch
                .par_iter()
                .map(|text| {
                    let toks = bpe.encode_ordinary(text);
                    let mut out = Vec::with_capacity(toks.len() + 1);
                    out.push(bos);
                    out.extend(toks);
                    out
                })
                .collect()
        });

        for doc in tokenized {
            let seq_id = self.next_seq_id;
            self.next_seq_id += 1;
            self.doc_buffer.insert((doc.len(), seq_id), doc);
        }
        Ok(())
    }

    /// Fills `out_row_buf` of shape `[B, T + 1]` in row-major `i64` layout and returns `(pq_idx, rg_idx, epoch)`.
    pub fn fill_next_batch(&mut self, out_row_buf: &mut [i64]) -> Result<(usize, usize, usize), String> {
        let row_capacity = self.t + 1;
        let expected = self.b * row_capacity;
        if out_row_buf.len() != expected {
            return Err(format!(
                "Output buffer length mismatch: expected {expected}, got {}",
                out_row_buf.len()
            ));
        }

        for row_idx in 0..self.b {
            let row_offset = row_idx * row_capacity;
            let mut pos = 0usize;
            while pos < row_capacity {
                while self.doc_buffer.len() < self.buffer_size {
                    self.refill_buffer()?;
                }

                let remaining = row_capacity - pos;
                // Find the largest doc length <= remaining, breaking ties by earliest seq_id.
                let best_key = self
                    .doc_buffer
                    .range(..=(remaining, u64::MAX))
                    .next_back()
                    .map(|(&(best_len, _), _)| {
                        *self
                            .doc_buffer
                            .range((best_len, 0)..=(best_len, u64::MAX))
                            .next()
                            .expect("best_len exists")
                            .0
                    });

                if let Some(key) = best_key {
                    let doc = self.doc_buffer.remove(&key).expect("key exists");
                    let doc_len = doc.len();
                    let dst = &mut out_row_buf[row_offset + pos..row_offset + pos + doc_len];
                    for (d, &tok) in dst.iter_mut().zip(doc.iter()) {
                        *d = tok as i64;
                    }
                    pos += doc_len;
                } else {
                    // No doc fits: pop the shortest doc (tie-breaking by earliest seq_id) and crop.
                    let (_, doc) = self.doc_buffer.pop_first().expect("doc_buffer non-empty");
                    let dst = &mut out_row_buf[row_offset + pos..row_offset + pos + remaining];
                    for (d, &tok) in dst.iter_mut().zip(doc[..remaining].iter()) {
                        *d = tok as i64;
                    }
                    pos += remaining;
                }
            }
        }

        Ok((self.pq_idx, self.rg_idx, self.epoch))
    }
}

/// Creates a new `RustDataLoader` over newline-separated UTF-8 parquet paths and a binary tokenizer blob.
/// Returns null on error.
#[no_mangle]
pub unsafe extern "C" fn nanochat_loader_new(
    paths_ptr: *const u8,
    paths_len: usize,
    tok_blob_ptr: *const u8,
    tok_blob_len: usize,
    b: usize,
    t: usize,
    ddp_rank: usize,
    ddp_world_size: usize,
    resume_pq_idx: usize,
    has_resume_rg: i32,
    resume_rg_idx: usize,
    resume_epoch: usize,
    tokenizer_batch_size: usize,
    buffer_size: usize,
    num_threads: usize,
    shuffle_seed: i64,
) -> *mut RustDataLoader {
    if paths_ptr.is_null() || tok_blob_ptr.is_null() {
        return std::ptr::null_mut();
    }

    let result = catch_unwind(AssertUnwindSafe(|| {
        let paths_bytes = unsafe { slice::from_raw_parts(paths_ptr, paths_len) };
        let paths_str = std::str::from_utf8(paths_bytes).map_err(|e| e.to_string())?;
        let parquet_paths: Vec<PathBuf> = paths_str
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(PathBuf::from)
            .collect();
        let tok_blob = unsafe { slice::from_raw_parts(tok_blob_ptr, tok_blob_len) };
        let resume_rg = if has_resume_rg != 0 {
            Some(resume_rg_idx)
        } else {
            None
        };

        RustDataLoader::new(
            parquet_paths,
            tok_blob,
            b,
            t,
            ddp_rank,
            ddp_world_size,
            resume_pq_idx,
            resume_rg,
            resume_epoch,
            tokenizer_batch_size,
            buffer_size,
            num_threads,
            shuffle_seed,
        )
    }));

    match result {
        Ok(Ok(loader)) => Box::into_raw(Box::new(loader)),
        Ok(Err(err)) => {
            eprintln!("[nanochat_fastdata] nanochat_loader_new error: {err}");
            std::ptr::null_mut()
        }
        Err(_) => {
            eprintln!("[nanochat_fastdata] nanochat_loader_new panicked");
            std::ptr::null_mut()
        }
    }
}

/// Fills the caller-provided `out_row_buf` (`B * (T + 1)` elements of `i64`) with the next packed batch.
/// Returns 0 on success, non-zero on error.
#[no_mangle]
pub unsafe extern "C" fn nanochat_loader_next_batch(
    loader: *mut RustDataLoader,
    out_row_buf: *mut i64,
    out_row_buf_len: usize,
    out_pq_idx: *mut u64,
    out_rg_idx: *mut u64,
    out_epoch: *mut u64,
) -> i32 {
    if loader.is_null() || out_row_buf.is_null() {
        return -1;
    }

    let result = catch_unwind(AssertUnwindSafe(|| {
        let loader_ref = unsafe { &mut *loader };
        let buf = unsafe { slice::from_raw_parts_mut(out_row_buf, out_row_buf_len) };
        let (pq_idx, rg_idx, epoch) = loader_ref.fill_next_batch(buf)?;
        if !out_pq_idx.is_null() {
            unsafe { *out_pq_idx = pq_idx as u64 };
        }
        if !out_rg_idx.is_null() {
            unsafe { *out_rg_idx = rg_idx as u64 };
        }
        if !out_epoch.is_null() {
            unsafe { *out_epoch = epoch as u64 };
        }
        Ok::<(), String>(())
    }));

    match result {
        Ok(Ok(())) => 0,
        Ok(Err(err)) => {
            eprintln!("[nanochat_fastdata] nanochat_loader_next_batch error: {err}");
            -2
        }
        Err(_) => {
            eprintln!("[nanochat_fastdata] nanochat_loader_next_batch panicked");
            -3
        }
    }
}

/// Frees a `RustDataLoader` created by `nanochat_loader_new`.
#[no_mangle]
pub unsafe extern "C" fn nanochat_loader_free(loader: *mut RustDataLoader) {
    if !loader.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(unsafe { Box::from_raw(loader) });
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_blob() -> Vec<u8> {
        let mut blob = Vec::new();
        blob.extend_from_slice(TOKENIZER_MAGIC);
        blob.extend_from_slice(&256u32.to_le_bytes()); // bos_token_id
        let pat = br"\S+|\s+";
        blob.extend_from_slice(&(pat.len() as u32).to_le_bytes());
        blob.extend_from_slice(pat);
        // 256 byte tokens
        blob.extend_from_slice(&256u32.to_le_bytes());
        for b in 0u32..256 {
            blob.extend_from_slice(&1u32.to_le_bytes());
            blob.push(b as u8);
            blob.extend_from_slice(&b.to_le_bytes());
        }
        // 1 special token
        blob.extend_from_slice(&1u32.to_le_bytes());
        let bos = b"<|bos|>";
        blob.extend_from_slice(&(bos.len() as u32).to_le_bytes());
        blob.extend_from_slice(bos);
        blob.extend_from_slice(&256u32.to_le_bytes());
        blob
    }

    #[test]
    fn test_parse_tokenizer_blob_and_encode() {
        let blob = make_test_blob();
        let (bpe, bos) = parse_tokenizer_blob(&blob).expect("blob should parse");
        assert_eq!(bos, 256);
        assert_eq!(bpe.encode_ordinary("hi"), vec![b'h' as u32, b'i' as u32]);
    }

    #[test]
    fn test_btreemap_tie_breaking_matches_python_fifo() {
        let mut doc_buffer: BTreeMap<(usize, u64), Vec<u32>> = BTreeMap::new();
        // Two docs of length 4 inserted at seq_id 0 and 1, one doc of length 6 at seq_id 2
        doc_buffer.insert((4, 0), vec![100, 1, 2, 3]);
        doc_buffer.insert((4, 1), vec![100, 4, 5, 6]);
        doc_buffer.insert((6, 2), vec![100, 7, 8, 9, 10, 11]);

        let remaining = 5usize;
        let best_key = doc_buffer
            .range(..=(remaining, u64::MAX))
            .next_back()
            .map(|(&(best_len, _), _)| {
                *doc_buffer
                    .range((best_len, 0)..=(best_len, u64::MAX))
                    .next()
                    .unwrap()
                    .0
            })
            .unwrap();
        // Should pick (4, 0), NOT (4, 1)
        assert_eq!(best_key, (4, 0));
        doc_buffer.remove(&best_key);

        // Next remaining = 1; nothing <= 1 fits -> pop_first should pick (4, 1) before (6, 2)
        let (popped_key, _) = doc_buffer.pop_first().unwrap();
        assert_eq!(popped_key, (4, 1));
    }

    #[test]
    fn test_splitmix64_determinism() {
        let mut a = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let mut b = a.clone();
        let mut c = a.clone();
        SplitMix64::new(42).shuffle(&mut a);
        SplitMix64::new(42).shuffle(&mut b);
        SplitMix64::new(99).shuffle(&mut c);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }
}
