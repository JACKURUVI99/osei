//! Measure the numbers the plan depends on.
use anyhow::Result;
use serde_json::{json, Value};
use tch::Device;

use crate::config::ModelConfig;
use crate::data::{self, Corpus};
use crate::model::Model;
use crate::train::{deterministic, Task, Trainer};

pub fn bench(preset: &str, steps: usize, batch: usize) -> Result<Value> {
    let cfg = ModelConfig::preset(preset).ok_or_else(|| anyhow::anyhow!("unknown preset"))?;
    deterministic();
    let device = Device::cuda_if_available();
    let dir = std::env::temp_dir().join(format!("osei-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("t.bin").to_string_lossy().to_string();
    data::synthetic(&path, cfg.vocab as u64, (40 * cfg.ctx as usize * 20).max(200_000), 0)?;
    let corpus = Corpus::open(&path, cfg.ctx as usize)?;
    let run = || -> (String, f64, f64) {
        let model = Model::new(cfg.clone(), 0, device);
        let task = Task { id: "b".into(), round: 0, worker: "w".into(), gid: 0, shard: 1, seed: 1, base: "b".into(),
                          intervals: 1, steps, batch, lr_micro: 300, warmup: 20, trial_share_milli: 0, trial_lr_micro: 0, replay: vec![0] };
        let mut tr = Trainer::new(&model, task, &corpus);
        let mut speeds = Vec::new();
        let mut last = 0.0;
        tr.run(steps, &|| false, &mut |_, loss, tps| { speeds.push(tps); last = loss; });
        speeds.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (hex::encode(tr.state_hash()), speeds[speeds.len() / 2], last)
    };
    let (h1, tps, loss) = run();
    let (h2, _, _) = run();
    std::fs::remove_dir_all(&dir).ok();
    let c = Model::new(cfg.clone(), 0, Device::Cpu).count();
    Ok(json!({ "preset": preset, "device": if device.is_cuda() { "cuda" } else { "cpu" },
               "parameters": { "core": c.core, "expert": c.expert, "experts": c.experts, "total": c.total, "per_token": c.per_token },
               "batch": batch, "context": cfg.ctx, "steps": steps, "tokens_per_sec": tps.round(),
               "final_loss": loss, "same_bits_twice": h1 == h2, "state_hash": &h1[..16] }))
}
