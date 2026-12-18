//! Token data.
//!
//! Text becomes one flat file of token numbers (u16, little-endian). The last
//! part is held back for tests and never trained on. The rest is cut into
//! shards, and each training task gets its own shard.
use anyhow::{bail, Result};

use crate::rng::Rng;

/// Fake text with learnable patterns, for tests. Each token depends on the one before.
pub fn synthetic(path: &str, vocab: u64, n: usize, seed: u64) -> Result<()> {
    let mut rng = Rng::new(seed);
    let next: Vec<u16> = (0..vocab * 4).map(|_| rng.below(vocab) as u16).collect();
    let mut bytes = Vec::with_capacity(n * 2);
    let mut t = 0u16;
    for _ in 0..n {
        t = if rng.below(10) == 0 { rng.below(vocab) as u16 } else { next[t as usize * 4 + rng.below(4) as usize] };
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

pub struct Corpus {
    tokens: Vec<u16>,
    pub ctx: usize,
    train_end: usize,
    pub n_shards: usize,
    shard_len: usize,
    n_suites: usize,
}

impl Corpus {
    pub fn open(path: &str, ctx: usize) -> Result<Self> {
        let raw = std::fs::read(path)?;
        let tokens: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let (n, n_shards, n_suites) = (tokens.len(), 16, 3);
        let train_end = n * 95 / 100;
        let shard_len = train_end / n_shards;
        if shard_len <= ctx + 1 || n - train_end < (n_suites + 1) * (ctx + 1) {
            bail!("not enough data for this context size");
        }
        Ok(Self { tokens, ctx, train_end, n_shards, shard_len, n_suites })
    }

    fn take(&self, starts: &[usize]) -> Vec<i64> {
        starts.iter().flat_map(|&s| self.tokens[s..s + self.ctx + 1].iter().map(|&t| t as i64)).collect()
    }

    /// A training batch of `size` rows, each ctx+1 tokens. It depends only on its
    /// inputs, so anyone can rebuild it. A quarter of the rows replay older shards.
    pub fn batch(&self, shard: usize, replay: &[usize], seed: u64, step: u64, size: usize) -> Vec<i64> {
        let mut rng = Rng::new(seed ^ step.wrapping_mul(0xA24B_AED4_963E_E407));
        let n_replay = if replay.is_empty() { 0 } else { size / 4 };
        let starts: Vec<usize> = (0..size)
            .map(|i| {
                let s = if i < size - n_replay { shard } else { replay[rng.below(replay.len() as u64) as usize] };
                s * self.shard_len + rng.below((self.shard_len - self.ctx - 1) as u64) as usize
            })
            .collect();
        self.take(&starts)
    }

    /// Up to m fixed sequences from one part of the held-back data. Returns (rows, tokens).
    fn held(&self, part: usize, m: usize) -> (usize, Vec<i64>) {
        let span = (self.tokens.len() - self.train_end) / (self.n_suites + 1);
        let m = m.min(span / (self.ctx + 1));
        let start = self.train_end + part * span;
        let starts: Vec<usize> = (0..m).map(|i| start + i * (self.ctx + 1)).collect();
        (m, self.take(&starts))
    }

    /// Sequences used to decide whether an update is an improvement.
    pub fn gate_set(&self, m: usize) -> (usize, Vec<i64>) {
        self.held(0, m)
    }

    /// Saved test sets. An update that makes any of them worse is rolled back.
    pub fn suites(&self, m: usize) -> Vec<(usize, Vec<i64>)> {
        (0..self.n_suites).map(|k| self.held(1 + k, m)).collect()
    }
}
