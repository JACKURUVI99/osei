//! Train a byte-level BPE tokenizer from scratch and turn text into token numbers.
use std::io::{BufRead, BufReader, Write};

use anyhow::{anyhow, bail, Result};
use tokenizers::models::bpe::{BpeTrainerBuilder, BPE};
use tokenizers::models::TrainerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{AddedToken, Tokenizer};

pub const END: &str = "<|end|>";

pub fn train(text_path: &str, vocab: usize, out_path: &str) -> Result<()> {
    let mut tok = Tokenizer::new(BPE::default());
    tok.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
    tok.with_decoder(Some(ByteLevel::default()));
    let mut trainer: TrainerWrapper = BpeTrainerBuilder::new()
        .vocab_size(vocab)
        .special_tokens(vec![AddedToken::from(END, true)])
        .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
        .show_progress(false)
        .build()
        .into();
    tok.train_from_files(&mut trainer, vec![text_path.to_string()]).map_err(|e| anyhow!("{e}"))?;
    tok.save(out_path, false).map_err(|e| anyhow!("{e}"))?;
    Ok(())
}

/// Write the whole text as u16 token numbers. Returns how many tokens were written.
pub fn encode(text_path: &str, tok_path: &str, out_path: &str) -> Result<usize> {
    let tok = Tokenizer::from_file(tok_path).map_err(|e| anyhow!("{e}"))?;
    if tok.get_vocab_size(true) > 65536 {
        bail!("vocabulary is too large for 16-bit token numbers");
    }
    let tmp = format!("{out_path}.tmp");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    let mut total = 0;
    let mut lines: Vec<String> = Vec::new();
    let mut flush = |lines: &mut Vec<String>, out: &mut std::io::BufWriter<std::fs::File>| -> Result<()> {
        for enc in tok.encode_batch(std::mem::take(lines), false).map_err(|e| anyhow!("{e}"))? {
            for &id in enc.get_ids() {
                out.write_all(&(id as u16).to_le_bytes())?;
            }
            total += enc.get_ids().len();
        }
        Ok(())
    };
    let mut reader = BufReader::new(std::fs::File::open(text_path)?);
    let mut buf = Vec::new();
    while reader.read_until(b'\n', &mut buf)? > 0 {
        lines.push(String::from_utf8_lossy(&buf).into_owned());
        buf.clear();
        if lines.len() >= 2000 {
            flush(&mut lines, &mut out)?;
        }
    }
    flush(&mut lines, &mut out)?;
    out.flush()?;
    drop(flush);
    std::fs::rename(&tmp, out_path)?;
    Ok(total)
}
