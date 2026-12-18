//! Training that gives the same bits every time.
//!
//! A training round is a pure function of (starting weights, task). That is
//! what lets a validator re-run any part of it and compare hashes.
use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use tch::{Device, Kind, Tensor};

use crate::crypto::{self, Hash};
use crate::data::Corpus;
use crate::model::{Model, F};

const B1: f64 = 0.9;
const B2: f64 = 0.95;
const EPS: f64 = 1e-8;
const DECAY: f64 = 0.01;
const CLIP: f64 = 1.0;
/// One-sided 99.9% confidence.
const Z: f64 = 3.09;
/// A trial expert is tested up to 20 times. Each test uses this stricter bar (1 in 20,000),
/// so the chance of ever accepting a useless expert stays below 1 in 1,000.
pub const Z_TRIAL: f64 = 3.89;
pub const TRIAL_LOOKS: u64 = 20;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Task {
    pub id: String,
    pub round: u64,
    pub worker: String,
    pub gid: usize,
    pub shard: usize,
    pub seed: u64,
    /// Hash of the model this task starts from.
    pub base: String,
    pub intervals: usize,
    /// Steps per interval.
    pub steps: usize,
    pub batch: usize,
    /// Learning rate in millionths, so the ledger holds no fractions.
    pub lr_micro: u64,
    pub warmup: u64,
    /// Share of tokens a trial expert sees, in thousandths.
    pub trial_share_milli: u64,
    /// Learning rate for the trial expert's own weights, in millionths. 0 = same as the rest.
    /// A new expert has far to go, so it does not use the reduced rate of a settled model.
    #[serde(default)]
    pub trial_lr_micro: u64,
    pub replay: Vec<usize>,
}

/// Call once at start-up, before any tensor work.
///
/// Turns on libtorch's deterministic mode, so every GPU operation used in
/// training gives the same bits on every run. Stops the program if it cannot,
/// because audits would be meaningless without it.
pub fn deterministic() {
    use std::ffi::{c_void, CString};
    if std::env::var("CUBLAS_WORKSPACE_CONFIG").is_err() {
        std::env::set_var("CUBLAS_WORKSPACE_CONFIG", ":4096:8");
    }
    let sym = |name: &str| -> *mut c_void {
        let c = CString::new(name).unwrap();
        // SAFETY: looking up a symbol in libraries that are already loaded.
        unsafe { libc::dlsym(libc::RTLD_DEFAULT, c.as_ptr()) }
    };
    // libtorch only finds the GPU if its CUDA library is loaded. Nothing links it by default.
    let cuda = CString::new("libtorch_cuda.so").unwrap();
    // SAFETY: loading a shared library by name; a failure just means no GPU.
    unsafe { libc::dlopen(cuda.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
    tch::Cuda::cudnn_set_benchmark(false);
    // at::globalContext().setDeterministicAlgorithms(true, false). The Rust bindings
    // do not offer this call, so it is reached by its C++ symbol name.
    let (ctx, set, get) = (sym("_ZN2at13globalContextEv"), sym("_ZN2at7Context26setDeterministicAlgorithmsEbb"),
                           sym("_ZNK2at7Context23deterministicAlgorithmsEv"));
    if ctx.is_null() || set.is_null() || get.is_null() {
        panic!("this libtorch build does not expose deterministic mode; OSEI needs it for audits");
    }
    // SAFETY: these are the functions named above, with the signatures libtorch 2.x declares.
    let on = unsafe {
        let ctx: extern "C" fn() -> *mut c_void = std::mem::transmute(ctx);
        let set: extern "C" fn(*mut c_void, bool, bool) = std::mem::transmute(set);
        let get: extern "C" fn(*const c_void) -> bool = std::mem::transmute(get);
        let c = ctx();
        set(c, true, false);
        get(c)
    };
    assert!(on, "could not turn on deterministic mode");
}

fn step_seed(seed: u64, step: u64) -> u64 {
    let h = crypto::sha384(&[&seed.to_be_bytes(), &step.to_be_bytes()]);
    u64::from_be_bytes(h[..8].try_into().unwrap())
}

/// Trains the core plus one group with a hand-written AdamW.
pub struct Trainer<'a> {
    pub model: &'a Model,
    pub task: Task,
    corpus: &'a Corpus,
    pub names: Vec<String>,
    params: Vec<Tensor>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    pub step: u64,
}

impl<'a> Trainer<'a> {
    pub fn new(model: &'a Model, task: Task, corpus: &'a Corpus) -> Self {
        let names = model.scope(task.gid);
        let params: Vec<Tensor> = names.iter().map(|n| model.p(n).shallow_clone()).collect();
        let m = params.iter().map(|p| p.zeros_like().set_requires_grad(false)).collect();
        let v = params.iter().map(|p| p.zeros_like().set_requires_grad(false)).collect();
        Self { model, task, corpus, names, params, m, v, step: 0 }
    }

    // ---- state that is hashed and audited ----------------------------------
    pub fn state(&self) -> BTreeMap<String, Tensor> {
        let mut out = BTreeMap::new();
        out.insert("step".to_string(), Tensor::from_slice(&[self.step as i64]));
        for (i, n) in self.names.iter().enumerate() {
            out.insert(format!("w.{n}"), self.params[i].detach());
            out.insert(format!("m.{n}"), self.m[i].shallow_clone());
            out.insert(format!("v.{n}"), self.v[i].shallow_clone());
        }
        out
    }

    pub fn state_hash(&self) -> Hash {
        crypto::hash_tensors(&self.state())
    }

    pub fn save_state(&self, path: &str) -> Result<()> {
        let tmp = format!("{path}.tmp{}", std::process::id());
        let named: Vec<(String, Tensor)> = self.state().into_iter().map(|(n, t)| (n, t.to_device(Device::Cpu))).collect();
        Tensor::write_safetensors(&named, &tmp)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_state(&mut self, path: &str) -> Result<()> {
        let st: BTreeMap<String, Tensor> = Tensor::read_safetensors(path)?.into_iter().collect();
        let get = |k: String| st.get(&k).ok_or_else(|| anyhow::anyhow!("state is missing {k}"));
        self.step = get("step".into())?.int64_value(&[0]) as u64;
        tch::no_grad(|| -> Result<()> {
            for i in 0..self.names.len() {
                let n = &self.names[i];
                for (dst, key) in [(&mut self.params[i], "w"), (&mut self.m[i], "m"), (&mut self.v[i], "v")] {
                    let src = get(format!("{key}.{n}"))?;
                    if src.size() != dst.size() || src.kind() != dst.kind() {
                        bail!("state does not fit the model: {n}");
                    }
                    dst.copy_(&src.to_device(dst.device()));
                }
            }
            Ok(())
        })
    }

    /// The current weights of everything this task trains.
    pub fn weights(&self) -> BTreeMap<String, Tensor> {
        self.names.iter().zip(&self.params).map(|(n, p)| (n.clone(), p.detach())).collect()
    }

    // ---- training ----------------------------------------------------------
    /// Run n steps. Returns false if it was asked to stop early.
    pub fn run(&mut self, n: usize, stop: &dyn Fn() -> bool, on_step: &mut dyn FnMut(u64, f64, f64)) -> bool {
        let (model, t) = (self.model, self.task.clone());
        let (ctx, dev) = (self.corpus.ctx as i64, model.device);
        let lr0 = t.lr_micro as f64 / 1e6;
        let trial_lr0 = t.trial_lr_micro as f64 / 1e6;
        let trial_row = model.flags.trial[t.gid].iter().position(|&x| x).filter(|_| trial_lr0 > lr0);
        let group_tag = format!(".moe.groups.{}.", t.gid);
        for _ in 0..n {
            if stop() {
                return false;
            }
            let t0 = Instant::now();
            let rows = self.corpus.batch(t.shard, &t.replay, t.seed, self.step, t.batch);
            let tokens = Tensor::from_slice(&rows).view([t.batch as i64, ctx + 1]).to_device(dev);
            let (inp, tgt) = (tokens.narrow(1, 0, ctx), tokens.narrow(1, 1, ctx));
            let out = model.forward(&inp, t.gid, t.trial_share_milli as f64 / 1000.0, step_seed(t.seed, self.step));
            let loss = out.logits.view([-1, model.cfg.vocab]).cross_entropy_for_logits(&tgt.reshape([-1]));
            let want = Tensor::full([t.batch as i64], t.gid as i64, (Kind::Int64, dev));
            let total = &loss + out.balance * 0.01 + model.route(&inp, false).cross_entropy_for_logits(&want) * 0.1;
            let grads = Tensor::run_backward(&[&total], &self.params, false, false);
            let sq: f64 = grads.iter().map(|g| (g * g).sum(Kind::Double).double_value(&[])).sum();
            let scale = (CLIP / (sq.sqrt() + 1e-6)).min(1.0);
            self.step += 1;
            let warm = (self.step as f64 / t.warmup.max(1) as f64).min(1.0);
            let lr = lr0 * warm;
            let (c1, c2) = (1.0 - B1.powi(self.step as i32), 1.0 - B2.powi(self.step as i32));
            tch::no_grad(|| {
                for i in 0..self.params.len() {
                    let g = &grads[i] * scale;
                    self.m[i] *= B1;
                    self.m[i] += &g * (1.0 - B1);
                    self.v[i] *= B2;
                    self.v[i] += &g * &g * (1.0 - B2);
                    if self.params[i].dim() >= 2 {
                        self.params[i] *= 1.0 - lr * DECAY;
                    }
                    let update = &self.m[i] / ((&self.v[i] / c2).sqrt() + EPS);
                    self.params[i] -= &update * (lr / c1);
                    if let Some(row) = trial_row.filter(|_| self.names[i].contains(&group_tag)) {
                        // The trial expert's rows take the larger step.
                        let mut own = self.params[i].narrow(0, row as i64, 1);
                        own -= update.narrow(0, row as i64, 1) * ((trial_lr0 * warm - lr) / c1);
                    }
                }
            });
            on_step(self.step, loss.double_value(&[]), (t.batch as i64 * ctx) as f64 / t0.elapsed().as_secs_f64());
        }
        true
    }
}

/// Loss of each sequence. Trial experts are not used. `seqs` is (rows, tokens).
pub fn seq_losses(model: &Model, seqs: &(usize, Vec<i64>), gid: Option<usize>) -> Vec<f64> {
    let (m, ctx) = (seqs.0, (seqs.1.len() / seqs.0.max(1)) as i64 - 1);
    let mut out = vec![0f64; m];
    tch::no_grad(|| {
        for start in (0..m).step_by(16) {
            let n = 16.min(m - start);
            let rows = &seqs.1[start * (ctx as usize + 1)..(start + n) * (ctx as usize + 1)];
            let tokens = Tensor::from_slice(rows).view([n as i64, ctx + 1]).to_device(model.device);
            let (inp, tgt) = (tokens.narrow(1, 0, ctx), tokens.narrow(1, 1, ctx));
            let groups: Vec<i64> = match gid {
                Some(g) => vec![g as i64; n],
                None => Vec::<i64>::try_from(model.route(&inp, true).argmax(-1, false)).unwrap(),
            };
            let mut uniq = groups.clone();
            uniq.sort();
            uniq.dedup();
            for g in uniq {
                let sel: Vec<i64> = (0..n as i64).filter(|&i| groups[i as usize] == g).collect();
                let idx = Tensor::from_slice(&sel).to_device(model.device);
                let logits = model.forward(&inp.index_select(0, &idx), g as usize, 0.0, 0).logits;
                let lp = logits.log_softmax(-1, F).gather(-1, &tgt.index_select(0, &idx).unsqueeze(-1), false);
                let per: Vec<f64> = Vec::<f64>::try_from(lp.squeeze_dim(-1).to_kind(Kind::Double).mean_dim(1, false, Kind::Double).neg()).unwrap();
                for (j, &i) in sel.iter().enumerate() {
                    out[start + i as usize] = per[j];
                }
            }
        }
    });
    out
}

pub fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Lower end of the 99.9% confidence range for the mean of a - b.
fn lower_bound(a: &[f64], b: &[f64]) -> f64 {
    lower_bound_at(a, b, Z)
}

fn lower_bound_at(a: &[f64], b: &[f64], z: f64) -> f64 {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let mu = mean(&d);
    let var = d.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (d.len() as f64 - 1.0);
    mu - z * var.sqrt() / (d.len() as f64).sqrt()
}

/// Like `improves`, with a chosen confidence bar `z`.
pub fn improves_at(old: &[f64], new: &[f64], margin: f64, z: f64) -> bool {
    lower_bound_at(old, new, z) > margin
}

/// True if `new` losses beat `old` by more than `margin`, with 99.9% confidence.
pub fn improves(old: &[f64], new: &[f64], margin: f64) -> bool {
    lower_bound(old, new) > margin
}

/// True if `new` is worse than `old` by more than `tolerance`, with 99.9% confidence.
pub fn regresses(old: &[f64], new: &[f64], tolerance: f64) -> bool {
    lower_bound(new, old) > tolerance
}
