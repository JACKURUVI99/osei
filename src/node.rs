//! The whole V0 loop on one machine: workers, validator, merge, rewards, growth.
//!
//! Workers take turns on the one GPU. Each trains from the same starting model
//! on its own shard, signs a commitment, and is audited before it is paid.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tch::{Device, Kind, Tensor};

use crate::config::ModelConfig;
use crate::crypto::{self, Hash, Keys};
use crate::data::Corpus;
use crate::ledger::{canon, emission, split_pool, Ledger, State, UNIT};
use crate::model::{group_of, Model, F};
use crate::train::{deterministic, improves, improves_at, mean, regresses, seq_losses, Task, Trainer, TRIAL_LOOKS, Z_TRIAL};

pub type Tensors = BTreeMap<String, Tensor>;
const SCALE: &str = "#scale";

/// Network rules. Written into the first ledger entry. Whole numbers only.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Params {
    /// Units paid per round at the start.
    pub emission: u64,
    /// The reward halves every this many rounds.
    pub halving: u64,
    pub stake: u64,
    pub intervals: usize,
    pub steps: usize,
    pub batch: usize,
    /// Learning rate in millionths.
    pub lr_micro: u64,
    pub warmup: u64,
    pub outer_lr_milli: u64,
    pub outer_mu_milli: u64,
    /// Sequences in each test set.
    pub gate_m: usize,
    /// How much worse a saved test set may get, in millionths of a nat.
    pub tolerance_micro: i64,
    pub duplicate_cos_milli: u64,
    pub max_experts: usize,
    pub trial_rounds: u64,
    pub trial_share_milli: u64,
    pub plateau_window: usize,
    pub plateau_gain_milli: u64,
    /// The learning rate can be halved at most this many times.
    pub max_lr_shift: u32,
    /// After a trial expert is removed, wait this many rounds before trying again.
    #[serde(default = "default_cooldown")]
    pub trial_cooldown: u64,
    /// A trial expert is tested every round from `trial_rounds` on, and removed after this many.
    #[serde(default = "default_trial_max")]
    pub trial_max_rounds: u64,
    /// After this many merged rounds in a row, the learning rate doubles back one step.
    #[serde(default = "default_recover")]
    pub lr_recover_after: u32,
}

fn default_cooldown() -> u64 {
    8
}

fn default_trial_max() -> u64 {
    16
}

fn default_recover() -> u32 {
    4
}

impl Default for Params {
    fn default() -> Self {
        Self { emission: 50 * UNIT, halving: 210_000, stake: 100 * UNIT, intervals: 4, steps: 10, batch: 8,
               lr_micro: 300, warmup: 20, outer_lr_milli: 700, outer_mu_milli: 900, gate_m: 64,
               tolerance_micro: 20_000, duplicate_cos_milli: 980, max_experts: 8, trial_rounds: 4,
               trial_share_milli: 250, plateau_window: 3, plateau_gain_milli: 10, max_lr_shift: 6,
               trial_cooldown: 8, trial_max_rounds: 16, lr_recover_after: 4 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Trial {
    pub gid: usize,
    pub idx: usize,
    /// The expert it was copied from.
    #[serde(default)]
    pub src: usize,
    /// Rounds it has been trained for.
    #[serde(default)]
    pub age: u64,
    /// Loss gain at its last test, in millionths of a nat.
    #[serde(default)]
    pub last_gain_micro: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Net {
    pub config: ModelConfig,
    pub round: u64,
    pub version: u64,
    pub workers: usize,
    pub trial: Option<Trial>,
    /// Loss on the gate set after each round.
    pub history: Vec<f64>,
    pub params: Params,
    /// How many times the learning rate has been halved.
    pub lr_shift: u32,
    pub last_merged: bool,
    /// No new trial starts before this round.
    #[serde(default)]
    pub next_trial_round: u64,
    /// Merged rounds in a row.
    #[serde(default)]
    pub merged_streak: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Commit {
    pub body: Value,
    pub public: String,
    pub sig: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct WorkerReport {
    pub ok: bool,
    pub reason: String,
    pub quality: f64,
    pub unique: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct RoundResult {
    pub round: u64,
    pub merged: bool,
    pub loss_before: f64,
    pub loss_after: f64,
    pub workers: BTreeMap<String, WorkerReport>,
    /// Units paid to each worker.
    pub paid: BTreeMap<String, u64>,
}

pub type Cheat<'a> = &'a dyn Fn(&Node, usize, &Task, &mut Commit, &Keys);

pub fn write_json<T: Serialize>(path: &str, v: &T) -> Result<()> {
    let tmp = format!("{path}.tmp{}", std::process::id());
    std::fs::write(&tmp, serde_json::to_vec_pretty(v)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn read_json<T: for<'a> Deserialize<'a>>(path: &str) -> Option<T> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

pub fn read_tensors(path: &str) -> Result<Tensors> {
    Ok(Tensor::read_safetensors(path)?.into_iter().collect())
}

pub fn write_tensors(t: &Tensors, path: &str) -> Result<()> {
    let tmp = format!("{path}.tmp{}", std::process::id());
    let named: Vec<(&String, Tensor)> = t.iter().map(|(n, x)| (n, x.to_device(Device::Cpu))).collect();
    Tensor::write_safetensors(&named, &tmp)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// The change in each tensor, stored as int8 plus one scale per row. About 4x smaller than full precision.
/// Each row (one expert, one token, one output unit) has its own scale, so a row that moves
/// a lot, such as a trial expert, does not blur the others.
pub fn quantize(fin: &Tensors, base: &Tensors) -> Tensors {
    let mut out = Tensors::new();
    for (n, f) in fin {
        let d = f.to_device(Device::Cpu) - base[n].to_device(Device::Cpu);
        let s = if d.dim() >= 2 {
            let rest: Vec<i64> = (1..d.dim() as i64).collect();
            d.abs().amax(rest.as_slice(), true) / 127.0
        } else {
            (d.abs().max() / 127.0).reshape([1])
        };
        let q = (&d / s.clamp_min(1e-30)).round().clamp(-127.0, 127.0).to_kind(Kind::Int8);
        out.insert(n.clone(), q);
        out.insert(format!("{n}{SCALE}"), s);
    }
    out
}

pub fn dequantize(delta: &Tensors, n: &str) -> Tensor {
    delta[n].to_kind(F) * &delta[&format!("{n}{SCALE}")]
}

pub fn delta_names(delta: &Tensors) -> Vec<String> {
    delta.keys().filter(|n| !n.ends_with(SCALE)).cloned().collect()
}

/// Plain mean for 1-2 workers. With 3 or more, drop the highest and lowest value of every weight.
pub fn robust_mean(parts: &[Tensor]) -> Tensor {
    let x = Tensor::stack(parts, 0);
    if parts.len() < 3 {
        return x.mean_dim(0, false, F);
    }
    x.sort(0, false).0.narrow(0, 1, parts.len() as i64 - 2).mean_dim(0, false, F)
}

fn hash_from_hex(s: &str) -> Result<Hash> {
    hex::decode(s)?.try_into().map_err(|_| anyhow!("not a hash"))
}

pub struct Node {
    pub home: String,
    pub device: Device,
    pub net: Option<Net>,
    pub ledger: Ledger,
    pub stop: Arc<AtomicBool>,
    speed: f64,
}

impl Node {
    pub fn open(home: &str, device: Device) -> Result<Self> {
        Ok(Self { home: home.into(), device, net: read_json(&format!("{home}/net.json")),
                  ledger: Ledger::open(&format!("{home}/ledger.jsonl"))?, stop: Arc::new(AtomicBool::new(false)),
                  speed: 0.0 })
    }

    // ---- paths -------------------------------------------------------------
    pub fn p(&self, rel: &str) -> String {
        format!("{}/{rel}", self.home)
    }

    fn net(&self) -> &Net {
        self.net.as_ref().expect("network is not set up")
    }

    pub fn model_path(&self, version: u64) -> String {
        self.p(&format!("model/v{version}.safetensors"))
    }

    pub fn keys(&self, name: &str) -> Result<Keys> {
        Keys::load_or_create(&self.p(&format!("keys/{name}.key")))
    }

    fn save_net(&self) -> Result<()> {
        write_json(&self.p("net.json"), self.net())
    }

    // ---- set-up ------------------------------------------------------------
    pub fn init(&mut self, cfg: ModelConfig, workers: usize, seed: u64, params: Params) -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        if self.net.is_some() {
            bail!("this folder already holds a network");
        }
        for d in ["keys", "model", "rounds"] {
            std::fs::create_dir_all(self.p(d))?;
        }
        std::fs::set_permissions(self.p("keys"), std::fs::Permissions::from_mode(0o700))?;
        let model = Model::new(cfg.clone(), seed, Device::Cpu);
        self.net = Some(Net { config: cfg.clone(), round: 0, version: 0, workers, trial: None, history: vec![],
                              params: params.clone(), lr_shift: 0, last_merged: true, next_trial_round: 0, merged_streak: 0 });
        model.save(&self.model_path(0))?;
        let val = self.keys("validator")?;
        self.ledger.append("genesis", json!({ "params": params, "config": cfg, "model": hex::encode(model.hash()) }), &val)?;
        for w in 0..workers {
            let k = self.keys(&format!("miner-{w}"))?;
            self.ledger.append("register", json!({ "address": k.address(), "public": hex::encode(k.public()),
                                                   "stake": params.stake }), &val)?;
        }
        self.save_net()
    }

    pub fn corpus(&self) -> Result<Corpus> {
        Corpus::open(&self.p("data/tokens.bin"), self.net().config.ctx as usize)
    }

    pub fn load_model(&self) -> Result<Model> {
        Model::load(&self.model_path(self.net().version), self.device)
    }

    /// Hash of the model every task in this round starts from.
    pub fn base_hash(&self) -> String {
        match self.ledger.last("model") {
            Some(e) => e.body["hash"].as_str().unwrap_or("").to_string(),
            None => self.ledger.entries[0].body["model"].as_str().unwrap_or("").to_string(),
        }
    }

    // ---- status ------------------------------------------------------------
    pub fn status(&self, update: Value) {
        let mut st: Value = read_json(&self.p("status.json")).unwrap_or_else(|| json!({}));
        if let (Some(m), Some(u)) = (st.as_object_mut(), update.as_object()) {
            for (k, v) in u {
                m.insert(k.clone(), v.clone());
            }
        }
        write_json(&self.p("status.json"), &st).ok();
    }

    /// What the miner page shows.
    pub fn summary(&self) -> Result<Value> {
        let Some(net) = &self.net else { return Ok(json!({ "ready": false })) };
        let st = self.ledger.state()?;
        let (mut coins, mut stake) = (0u64, 0u64);
        for w in 0..net.workers {
            let a = self.keys(&format!("miner-{w}"))?.address();
            coins += st.balances.get(&a).copied().unwrap_or(0);
            stake += st.stakes.get(&a).copied().unwrap_or(0);
        }
        let sizes: Vec<usize> = self.ledger.last("model").and_then(|e| serde_json::from_value(e.body["sizes"].clone()).ok())
            .unwrap_or_else(|| vec![net.config.group_size]);
        Ok(json!({ "ready": true, "round": net.round, "version": net.version,
                   "experts": sizes.iter().sum::<usize>(), "params": Model::count_for(&net.config, &sizes),
                   "coins": coins as f64 / UNIT as f64, "stake": stake as f64 / UNIT as f64,
                   "loss": net.history.last(), "trial": net.trial,
                   "live": read_json::<Value>(&self.p("status.json")).unwrap_or_else(|| json!({})) }))
    }

    // ---- worker ------------------------------------------------------------
    fn round_dir(&self, task: &Task) -> String {
        self.p(&format!("rounds/{}/{}", task.round, task.worker))
    }

    /// Train one task. Saves a state at every interval boundary so any interval can be audited.
    ///
    /// Returns the signed commitment, or None if asked to stop. Safe to call again: it resumes.
    pub fn work(&mut self, task: &Task, keys: &Keys) -> Result<Option<Commit>> {
        let d = self.round_dir(task);
        std::fs::create_dir_all(&d)?;
        write_json(&format!("{d}/task.json"), task)?;
        let (model, corpus) = (self.load_model()?, self.corpus()?);
        let mut tr = Trainer::new(&model, task.clone(), &corpus);
        let base: Tensors = tr.weights().into_iter().map(|(n, w)| (n, w.to_device(Device::Cpu).copy())).collect();
        let mut hashes: Vec<String> = read_json(&format!("{d}/hashes.json")).unwrap_or_default();
        if hashes.is_empty() {
            tr.save_state(&format!("{d}/state_0.safetensors"))?;
            hashes.push(hex::encode(tr.state_hash()));
            write_json(&format!("{d}/hashes.json"), &hashes)?;
        } else {
            tr.load_state(&format!("{d}/state_{}.safetensors", hashes.len() - 1))?;
        }
        let total = task.intervals * task.steps;
        let (stop, round, cuda) = (self.stop.clone(), task.round, self.device.is_cuda());
        let mut speed = self.speed;
        let status_path = self.p("status.json");
        while hashes.len() <= task.intervals {
            let mut on_step = |step: u64, loss: f64, tps: f64| {
                speed = if speed == 0.0 { tps } else { 0.9 * speed + 0.1 * tps };
                if step % 2 == 0 {
                    let mut st: Value = read_json(&status_path).unwrap_or_else(|| json!({}));
                    st["state"] = json!("mining");
                    st["round"] = json!(round);
                    st["step"] = json!(step);
                    st["steps"] = json!(total);
                    st["loss"] = json!((loss * 1e4).round() / 1e4);
                    st["tokens_per_sec"] = json!(speed.round());
                    st["gpu"] = json!(cuda);
                    write_json(&status_path, &st).ok();
                }
            };
            if !tr.run(task.steps, &|| stop.load(Ordering::Relaxed), &mut on_step) {
                self.speed = speed;
                return Ok(None);
            }
            tr.save_state(&format!("{d}/state_{}.safetensors", hashes.len()))?;
            hashes.push(hex::encode(tr.state_hash()));
            write_json(&format!("{d}/hashes.json"), &hashes)?;
        }
        self.speed = speed;
        let delta = quantize(&tr.weights(), &base);
        write_tensors(&delta, &format!("{d}/delta.safetensors"))?;
        let leaves: Vec<Hash> = hashes.iter().map(|h| hash_from_hex(h)).collect::<Result<_>>()?;
        let body = json!({ "task": task.id, "worker": keys.address(), "base": task.base,
                           "root": hex::encode(crypto::merkle_root(&leaves)),
                           "delta": hex::encode(crypto::hash_tensors(&delta)),
                           "intervals": task.intervals, "steps": task.steps,
                           "tokens": total * task.batch * self.net().config.ctx as usize });
        let commit = Commit { sig: hex::encode(keys.sign(&canon(&body))?), public: hex::encode(keys.public()), body };
        write_json(&format!("{d}/commit.json"), &commit)?;
        Ok(Some(commit))
    }

    /// What a worker hands to the validator for interval boundary i: the state file and its proof.
    pub fn prove(&self, task: &Task, i: usize) -> Result<(String, Vec<(String, bool)>)> {
        let d = self.round_dir(task);
        let hashes: Vec<String> = read_json(&format!("{d}/hashes.json")).ok_or_else(|| anyhow!("no hashes"))?;
        let leaves: Vec<Hash> = hashes.iter().map(|h| hash_from_hex(h)).collect::<Result<_>>()?;
        if i >= leaves.len() {
            bail!("no such interval");
        }
        Ok((format!("{d}/state_{i}.safetensors"), crypto::merkle_proof(&leaves, i)))
    }

    // ---- validator ---------------------------------------------------------
    /// Which interval a nonce selects for a commitment.
    pub fn audit_index(commit: &Commit, nonce: &[u8], intervals: usize) -> usize {
        let root = hex::decode(commit.body["root"].as_str().unwrap_or("")).unwrap_or_default();
        let h = crypto::sha384(&[&root, nonce]);
        (u64::from_be_bytes(h[40..48].try_into().unwrap()) % intervals as u64) as usize
    }

    /// Re-run one random interval and compare bits. Returns (ok, reason, interval).
    pub fn audit(&self, task: &Task, commit: &Commit, nonce: &[u8]) -> (bool, String, usize) {
        let index = Self::audit_index(commit, nonce, task.intervals);
        match self.audit_inner(task, commit, index) {
            Ok(()) => (true, "ok".into(), index),
            Err(e) => (false, e.to_string(), index),
        }
    }

    fn audit_inner(&self, task: &Task, commit: &Commit, index: usize) -> Result<()> {
        let b = &commit.body;
        let public = hex::decode(&commit.public)?;
        if !crypto::verify(&public, &canon(b), &hex::decode(&commit.sig)?) {
            bail!("bad signature");
        }
        let n = task.intervals;
        if b["worker"] != json!(crypto::address(&public)) || b["worker"] != json!(task.worker) || b["task"] != json!(task.id)
            || b["base"] != json!(task.base) || b["intervals"] != json!(n) || b["steps"] != json!(task.steps)
            || b["tokens"] != json!(n * task.steps * task.batch * self.net().config.ctx as usize) {
            bail!("commitment does not match the task");
        }
        let root = hash_from_hex(b["root"].as_str().unwrap_or(""))?;
        let (model, corpus) = (self.load_model()?, self.corpus()?);
        let mut tr = Trainer::new(&model, task.clone(), &corpus);
        let base: Tensors = tr.weights().into_iter().map(|(k, w)| (k, w.to_device(Device::Cpu).copy())).collect();
        // 1. The run must start from the agreed model with an empty optimizer.
        if !crypto::merkle_verify(&root, 0, &tr.state_hash(), &self.prove(task, 0)?.1) {
            bail!("did not start from the agreed model");
        }
        // 2. Re-run the chosen interval.
        let (path, proof) = self.prove(task, index)?;
        tr.load_state(&path).map_err(|_| anyhow!("state {index} is unreadable"))?;
        if tr.step != (index * task.steps) as u64 || !crypto::merkle_verify(&root, index, &tr.state_hash(), &proof) {
            bail!("state {index} is not the committed one");
        }
        tr.run(task.steps, &|| false, &mut |_, _, _| {});
        if !crypto::merkle_verify(&root, index + 1, &tr.state_hash(), &self.prove(task, index + 1)?.1) {
            bail!("interval {index} does not reproduce");
        }
        // 3. The update that gets merged must be the end of the committed run.
        let (path, proof) = self.prove(task, n)?;
        tr.load_state(&path).map_err(|_| anyhow!("final state is unreadable"))?;
        if !crypto::merkle_verify(&root, n, &tr.state_hash(), &proof) {
            bail!("final state is not the committed one");
        }
        let delta = read_tensors(&format!("{}/delta.safetensors", self.round_dir(task)))?;
        let want = b["delta"].as_str().unwrap_or("");
        if hex::encode(crypto::hash_tensors(&delta)) != want
            || hex::encode(crypto::hash_tensors(&quantize(&tr.weights(), &base))) != want {
            bail!("update does not match the trained weights");
        }
        Ok(())
    }

    // ---- one round ---------------------------------------------------------
    pub fn make_task(&self, w: usize, addr: &str) -> Result<Task> {
        let net = self.net();
        let (p, r, m) = (&net.params, net.round, net.workers as u64);
        let n_shards = self.corpus()?.n_shards as u64;
        let mut seen: Vec<usize> = (0..r).flat_map(|q| (0..m).map(move |x| ((q * m + x) % n_shards) as usize)).collect();
        seen.sort();
        seen.dedup();
        let head = hex::decode(self.ledger.head())?;
        let seed = u64::from_be_bytes(crypto::sha384(&[&head, &r.to_be_bytes(), &(w as u64).to_be_bytes()])[..8].try_into()?);
        Ok(Task { id: format!("r{r}-w{w}"), round: r, worker: addr.into(), gid: 0,
                  shard: ((r * m + w as u64) % n_shards) as usize, seed, base: self.base_hash(),
                  intervals: p.intervals, steps: p.steps, batch: p.batch,
                  lr_micro: (p.lr_micro >> net.lr_shift).max(1),
                  warmup: p.warmup.min(((p.intervals * p.steps) as u64 / 4).max(1)),
                  trial_share_milli: if net.trial.is_some() { p.trial_share_milli } else { 0 },
                  trial_lr_micro: if net.trial.is_some() { p.lr_micro } else { 0 },
                  replay: seen.into_iter().rev().take(8).rev().collect() })
    }

    fn set(model: &Model, weights: &Tensors) {
        tch::no_grad(|| {
            for (n, w) in weights {
                model.p(n).shallow_clone().copy_(&w.to_device(model.device));
            }
        });
    }

    /// Train, audit, score, merge and pay. `cheat` lets tests plant a dishonest worker.
    pub fn run_round(&mut self, cheat: Option<Cheat>) -> Result<Option<RoundResult>> {
        deterministic();
        let val = self.keys("validator")?;
        // If a crash hit after a round was paid but before it was noted here, trust the ledger.
        let next = self.ledger.state()?.next_round;
        let last_version = self.ledger.last("model").and_then(|e| e.body["version"].as_u64());
        {
            let net = self.net.as_mut().expect("network is not set up");
            net.round = next;
            if let Some(v) = last_version {
                if std::path::Path::new(&format!("{}/model/v{v}.safetensors", self.home)).exists() {
                    net.version = v;
                }
            }
        }
        let (p, r, workers) = (self.net().params.clone(), self.net().round, self.net().workers);
        let corpus = self.corpus()?;
        let (mut commits, mut tasks) = (BTreeMap::new(), BTreeMap::new());
        for w in 0..workers {
            let k = self.keys(&format!("miner-{w}"))?;
            let saved: Option<Task> = read_json(&self.p(&format!("rounds/{r}/{}/task.json", k.address())));
            // A saved task from before a crash is only good if the model has not moved on since.
            let stale = saved.as_ref().map(|t| t.base != self.base_hash()).unwrap_or(false);
            if stale {
                std::fs::remove_dir_all(self.p(&format!("rounds/{r}/{}", k.address()))).ok();
            }
            let task = match saved.filter(|_| !stale) {
                Some(t) => t,
                None => {
                    let t = self.make_task(w, &k.address())?;
                    self.ledger.append("task", serde_json::to_value(&t)?, &val)?;
                    t
                }
            };
            let Some(mut commit) = self.work(&task, &k)? else {
                self.status(json!({ "state": "stopped" }));
                return Ok(None);
            };
            if let Some(c) = cheat {
                c(self, w, &task, &mut commit, &k);
            }
            tasks.insert(k.address(), task);
            commits.insert(k.address(), commit);
        }
        for c in commits.values() {
            let done = self.ledger.entries.iter().any(|e| e.kind == "commit" && e.body["body"]["task"] == c.body["task"]);
            if !done {
                self.ledger.append("commit", serde_json::to_value(c)?, &val)?;
            }
        }

        self.status(json!({ "state": "checking" }));
        let mut model = self.load_model()?;
        let (gate, suites) = (corpus.gate_set(p.gate_m), corpus.suites(p.gate_m));
        let base_gate = seq_losses(&model, &gate, None);
        let base_suites: Vec<Vec<f64>> = suites.iter().map(|s| seq_losses(&model, s, None)).collect();
        let base_w: Tensors = model.params.iter().map(|(n, t)| (n.clone(), t.detach().copy())).collect();
        let mut scores: BTreeMap<String, u128> = BTreeMap::new();
        let (mut good, mut passed) = (BTreeMap::<String, Tensors>::new(), BTreeMap::<String, Tensors>::new());
        let mut report = BTreeMap::new();
        for (addr, c) in &commits {
            let task = &tasks[addr];
            let mut nonce = [0u8; 32];   // chosen only after the commitment is on the ledger
            getrandom::getrandom(&mut nonce).map_err(|e| anyhow!("no randomness: {e}"))?;
            let (ok, reason, index) = self.audit(task, c, &nonce);
            self.ledger.append("audit", json!({ "task": task.id, "nonce": hex::encode(nonce), "interval": index,
                                                "ok": ok, "reason": reason }), &val)?;
            let (mut quality, mut unique) = (0.0f64, true);
            if !ok {
                self.ledger.append("slash", json!({ "address": addr, "amount": p.stake, "task": task.id }), &val)?;
            } else {
                let delta = read_tensors(&format!("{}/delta.safetensors", self.round_dir(task)))?;
                let names = delta_names(&delta);
                let cand: Tensors = names.iter().map(|n| (n.clone(), &base_w[n] + dequantize(&delta, n).to_device(self.device))).collect();
                Self::set(&model, &cand);
                let new = seq_losses(&model, &gate, None);
                quality = (mean(&base_gate) - mean(&new)).max(0.0);
                Self::set(&model, &names.iter().map(|n| (n.clone(), base_w[n].shallow_clone())).collect());
                for other in good.values() {    // a copy of someone else's update earns nothing
                    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
                    for n in names.iter().filter(|n| other.contains_key(*n)) {
                        let (a, b) = (dequantize(&delta, n), dequantize(other, n));
                        dot += (&a * &b).sum(Kind::Double).double_value(&[]);
                        na += (&a * &a).sum(Kind::Double).double_value(&[]);
                        nb += (&b * &b).sum(Kind::Double).double_value(&[]);
                    }
                    if na == 0.0 || nb == 0.0 || dot / (na.sqrt() * nb.sqrt()) > p.duplicate_cos_milli as f64 / 1000.0 {
                        unique = false;
                    }
                }
                if quality > 0.0 && unique {
                    good.insert(addr.clone(), delta.iter().map(|(k, v)| (k.clone(), v.shallow_clone())).collect());
                }
                passed.insert(addr.clone(), delta);
            }
            // score = verified work x quality x uniqueness x compliance, all whole numbers
            let tokens = c.body["tokens"].as_u64().unwrap_or(0) as u128;
            scores.insert(addr.clone(), tokens * (quality * 1e6) as u128 * unique as u128 * ok as u128);
            report.insert(addr.clone(), WorkerReport { ok, reason, quality, unique });
        }

        let (mut merged, mut new_loss) = (false, mean(&base_gate));
        if !good.is_empty() {
            let mut names: Vec<String> = good.values().flat_map(delta_names).collect();
            names.sort();
            names.dedup();
            let avg: Tensors = names.iter().map(|n| {
                let parts: Vec<Tensor> = good.values().filter(|d| d.contains_key(n)).map(|d| dequantize(d, n)).collect();
                (n.clone(), robust_mean(&parts).to_device(self.device))
            }).collect();
            let mom = self.outer();
            let restore: Tensors = names.iter().map(|n| (n.clone(), base_w[n].shallow_clone())).collect();
            // First try momentum, then a plain average.
            for (lr, mu) in [(p.outer_lr_milli as f64 / 1000.0, p.outer_mu_milli as f64 / 1000.0), (1.0, 0.0)] {
                let new_mom: Tensors = if mu > 0.0 {
                    names.iter().map(|n| {
                        let old = mom.get(n).filter(|m| m.size() == avg[n].size()).map(|m| m.to_device(self.device))
                            .unwrap_or_else(|| avg[n].zeros_like());
                        (n.clone(), old * mu + &avg[n])
                    }).collect()
                } else {
                    Tensors::new()
                };
                let cand: Tensors = names.iter().map(|n| {
                    let step = if mu > 0.0 { &avg[n] + &new_mom[n] * mu } else { avg[n].shallow_clone() };
                    (n.clone(), &base_w[n] + step * lr)
                }).collect();
                Self::set(&model, &cand);
                let cand_gate = seq_losses(&model, &gate, None);
                let tol = p.tolerance_micro as f64 / 1e6;
                let worse = suites.iter().zip(&base_suites).any(|(s, b)| regresses(b, &seq_losses(&model, s, None), tol));
                if improves(&base_gate, &cand_gate, 0.0) && !worse {
                    merged = true;
                    new_loss = mean(&cand_gate);
                    self.save_outer(&new_mom)?;
                    break;
                }
                Self::set(&model, &restore);
            }
            if !merged {
                self.save_outer(&Tensors::new())?;      // a refused step means the old momentum points the wrong way
            }
        }
        // A trial expert is switched off, so training it cannot change the model's answers.
        // Its weights are therefore updated from every audited worker, even when the merge is refused.
        let trial = self.net().trial.clone();
        let trained_trial = trial.is_some() && !passed.is_empty();
        if let (Some(t), true) = (&trial, trained_trial) {
            tch::no_grad(|| {
                for (n, param) in &model.params {
                    if group_of(n) == Some(t.gid) {
                        let parts: Vec<Tensor> = passed.values().filter(|d| d.contains_key(n))
                            .map(|d| dequantize(d, n).get(t.idx as i64)).collect();
                        if !parts.is_empty() {
                            let row = base_w[n].get(t.idx as i64) + robust_mean(&parts).to_device(self.device);
                            param.narrow(0, t.idx as i64, 1).copy_(&row.unsqueeze(0));
                        }
                    }
                }
            });
        }
        if merged || trained_trial {
            let version = self.net().version + 1;
            self.net.as_mut().unwrap().version = version;
            model.save(&self.model_path(version))?;
            let why = if merged { "merge" } else { "trial expert trained" };
            self.ledger.append("model", json!({ "round": r, "version": version, "why": why, "sizes": model.sizes(),
                                                "hash": hex::encode(model.hash()),
                                                "workers": good.keys().collect::<Vec<_>>() }), &val)?;
        }
        let pool = emission(r, p.emission, p.halving) + self.ledger.state()?.carry;
        let amounts = if merged { split_pool(pool, &scores) } else { scores.keys().map(|a| (a.clone(), 0)).collect() };
        let score_text: BTreeMap<&String, String> = scores.iter().map(|(a, s)| (a, s.to_string())).collect();
        self.ledger.append("payout", json!({ "round": r, "amounts": amounts, "scores": score_text }), &val)?;
        {
            let net = self.net.as_mut().unwrap();
            net.history.push(new_loss);     // every round counts, so a stall shows up as a plateau
            net.last_merged = merged;
            if merged {
                // Steady progress: try the larger step again.
                net.merged_streak += 1;
                if net.merged_streak >= p.lr_recover_after && net.lr_shift > 0 {
                    net.lr_shift -= 1;
                    net.merged_streak = 0;
                }
            } else {
                // Nothing helped at this learning rate, so the next rounds take smaller steps.
                net.lr_shift = (net.lr_shift + 1).min(p.max_lr_shift);
                net.merged_streak = 0;
            }
            net.round += 1;
        }
        self.save_net()?;
        self.grow(&mut model, &corpus)?;
        self.clean(r)?;
        let result = RoundResult { round: r, merged, loss_before: mean(&base_gate), loss_after: new_loss,
                                   workers: report, paid: amounts };
        self.status(json!({ "state": "idle", "last": result }));
        Ok(Some(result))
    }

    fn outer(&self) -> Tensors {
        read_tensors(&self.p("model/outer.safetensors")).unwrap_or_default()
    }

    fn save_outer(&self, mom: &Tensors) -> Result<()> {
        let path = self.p("model/outer.safetensors");
        if mom.is_empty() {
            std::fs::remove_file(&path).ok();
            return Ok(());
        }
        let mut all = self.outer();
        for (n, t) in mom {
            all.insert(n.clone(), t.to_device(Device::Cpu));
        }
        write_tensors(&all, &path)
    }

    /// Audited states are large. Keep the small records, drop the rest.
    fn clean(&self, r: u64) -> Result<()> {
        if let Ok(workers) = std::fs::read_dir(self.p(&format!("rounds/{r}"))) {
            for w in workers.flatten() {
                for f in std::fs::read_dir(w.path())?.flatten() {
                    if f.file_name().to_string_lossy().ends_with(".safetensors") {
                        std::fs::remove_file(f.path()).ok();
                    }
                }
            }
        }
        let v = self.net().version;
        let keep = [format!("v{v}.safetensors"), format!("v{}.safetensors", v.saturating_sub(1)), "outer.safetensors".to_string()];
        for f in std::fs::read_dir(self.p("model"))?.flatten() {
            if !keep.contains(&f.file_name().to_string_lossy().to_string()) {
                std::fs::remove_file(f.path()).ok();
            }
        }
        Ok(())
    }

    // ---- growth ------------------------------------------------------------
    /// Share of tokens each expert of a group handles, measured on a few held-back sequences.
    fn load_of(&self, model: &Model, corpus: &Corpus, gid: usize) -> Vec<f64> {
        let (m, rows) = corpus.gate_set(8);
        let ctx = (rows.len() / m) as i64 - 1;
        let tokens = Tensor::from_slice(&rows).view([m as i64, ctx + 1]).to_device(model.device).narrow(1, 0, ctx);
        tch::no_grad(|| Vec::<f64>::try_from(model.forward(&tokens, gid, 0.0, 0).load.to_kind(Kind::Double)).unwrap())
    }

    /// Grow only when progress has stalled for a reason that smaller steps cannot fix.
    pub fn want_growth(&self, model: &Model, corpus: &Corpus) -> bool {
        let net = self.net();
        let (p, h) = (&net.params, &net.history);
        let w = p.plateau_window;
        if net.trial.is_some() || net.round < net.next_trial_round || model.sizes().iter().sum::<usize>() >= p.max_experts
            || model.sizes()[0] >= model.cfg.max_group_size || h.len() <= w {
            return false;
        }
        let before = h[h.len() - 1 - w];
        let plateau = before - h[h.len() - 1] < p.plateau_gain_milli as f64 / 1000.0 * before;
        let lr_settled = net.last_merged || net.lr_shift >= p.max_lr_shift;
        let load = self.load_of(model, corpus, 0);
        let on: Vec<f64> = load.iter().zip(&model.flags.enabled[0]).filter(|(_, &e)| e).map(|(l, _)| *l).collect();
        let busy = on.iter().cloned().fold(f64::INFINITY, f64::min) >= 0.5 / on.len() as f64;
        plateau && lr_settled && busy
    }

    fn structure_changed(&mut self, model: &Model, why: &str, extra: Value) -> Result<()> {
        let version = self.net().version + 1;
        self.net.as_mut().unwrap().version = version;
        model.save(&self.model_path(version))?;
        self.save_outer(&Tensors::new())?;      // momentum no longer fits the new shapes
        let mut body = json!({ "round": self.net().round, "version": version, "why": why, "sizes": model.sizes(),
                               "hash": hex::encode(model.hash()) });
        for (k, v) in extra.as_object().into_iter().flatten() {
            body[k] = v.clone();
        }
        let val = self.keys("validator")?;
        self.ledger.append("model", body, &val)?;
        self.save_net()
    }

    /// Add one trial expert. The model's answers do not change when it is added.
    pub fn start_trial(&mut self, model: &mut Model, corpus: &Corpus) -> Result<usize> {
        let load = self.load_of(model, corpus, 0);
        let src = (0..load.len()).filter(|&i| model.flags.enabled[0][i])
            .max_by(|&a, &b| load[a].partial_cmp(&load[b]).unwrap()).unwrap_or(0);
        let seed = u64::from_be_bytes(hex::decode(self.ledger.head())?[..8].try_into()?);
        let idx = model.add_expert(0, src, seed)?;
        self.net.as_mut().unwrap().trial = Some(Trial { gid: 0, idx, src, age: 0, last_gain_micro: 0 });
        self.structure_changed(model, "trial expert added", json!({ "expert": idx }))?;
        Ok(idx)
    }

    fn grow(&mut self, model: &mut Model, corpus: &Corpus) -> Result<()> {
        let p = self.net().params.clone();
        match self.net().trial.clone() {
            Some(mut trial) => {
                trial.age += 1;
                if trial.age < p.trial_rounds {
                    self.net.as_mut().unwrap().trial = Some(trial);
                    return self.save_net();
                }
                let mut sets = vec![corpus.gate_set(p.gate_m)];
                sets.extend(corpus.suites(p.gate_m));
                let before: Vec<Vec<f64>> = sets.iter().map(|s| seq_losses(model, s, None)).collect();
                model.accept_expert(trial.gid, trial.idx);
                let after: Vec<Vec<f64>> = sets.iter().map(|s| seq_losses(model, s, None)).collect();
                let tol = p.tolerance_micro as f64 / 1e6;
                let keep = improves_at(&before[0], &after[0], 0.0, Z_TRIAL)
                    && !before[1..].iter().zip(&after[1..]).any(|(b, a)| regresses(b, a, tol));
                let gain = mean(&before[0]) - mean(&after[0]);
                trial.last_gain_micro = (gain * 1e6).round() as i64;
                let last_look = trial.age >= p.trial_max_rounds.min(p.trial_rounds + TRIAL_LOOKS - 1);
                if !keep && !last_look {
                    // Not good enough yet. Switch it off again and keep training it.
                    model.flags.enabled[trial.gid][trial.idx] = false;
                    model.flags.trial[trial.gid][trial.idx] = true;
                    self.net.as_mut().unwrap().trial = Some(trial);
                    return self.save_net();
                }
                // How far the new expert has moved away from the one it was copied from.
                let w1 = model.p(&format!("blocks.{}.moe.groups.{}.w1", model.cfg.moe_layers[0], trial.gid));
                let (own, src) = (w1.get(trial.idx as i64), w1.get(trial.src as i64));
                let apart = ((&own - &src).norm().double_value(&[]) / src.norm().double_value(&[]).max(1e-12) * 1e6).round() as i64;
                if !keep {
                    model.remove_expert(trial.gid, trial.idx)?;
                }
                let net = self.net.as_mut().unwrap();
                net.trial = None;
                if keep {
                    net.history.push(mean(&after[0]));
                } else {
                    net.next_trial_round = net.round + p.trial_cooldown;
                }
                let why = if keep { "trial expert accepted" } else { "trial expert removed" };
                self.structure_changed(model, why, json!({ "expert": trial.idx, "gain_micro": trial.last_gain_micro,
                                                           "rounds": trial.age, "apart_micro": apart }))
            }
            None if self.want_growth(model, corpus) => self.start_trial(model, corpus).map(|_| ()),
            None => Ok(()),
        }
    }

    // ---- checks ------------------------------------------------------------
    /// Replay the ledger and check the model file is the one the ledger names.
    pub fn verify(&self) -> Result<State> {
        let st = self.ledger.state()?;
        let got = hex::encode(Model::load(&self.model_path(self.net().version), Device::Cpu)?.hash());
        if got != self.base_hash() {
            bail!("model file does not match the ledger");
        }
        Ok(st)
    }
}
