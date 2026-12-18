//! The growing model: a shared core plus groups of experts.
//!
//! Every token uses the core and the best 2 experts of one group. The group
//! is picked once per sequence, so a worker only needs the core and one group.
use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use tch::{Device, Kind, Tensor};

use crate::config::ModelConfig;
use crate::rng::Rng;

pub const F: Kind = Kind::Float;
const PARTS: [&str; 5] = ["w1", "b1", "w2", "b2", "router"];
const META: &str = "__meta__";

/// Which experts and groups are in use. Saved with the weights.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Flags {
    pub enabled: Vec<Vec<bool>>,
    pub trial: Vec<Vec<bool>>,
    pub group_enabled: Vec<bool>,
}

#[derive(Serialize, Deserialize)]
struct Meta {
    config: ModelConfig,
    flags: Flags,
}

pub struct Out {
    pub logits: Tensor,
    /// Pushes the router to spread tokens over the experts.
    pub balance: Tensor,
    /// Share of tokens whose first choice was each expert.
    pub load: Tensor,
}

pub struct Count {
    pub core: i64,
    pub expert: i64,
    pub experts: usize,
    pub total: i64,
    pub per_token: i64,
}

pub struct Model {
    pub cfg: ModelConfig,
    pub params: BTreeMap<String, Tensor>,
    pub flags: Flags,
    pub device: Device,
    /// bfloat16 maths on the GPU, full precision weights.
    pub half: bool,
    cos: Tensor,
    sin: Tensor,
}

fn leaf(data: Vec<f32>, shape: &[i64], device: Device) -> Tensor {
    Tensor::from_slice(&data).reshape(shape).to_device(device).set_requires_grad(true)
}

/// Group number a parameter belongs to, or None for the shared core.
pub fn group_of(name: &str) -> Option<usize> {
    name.split(".groups.").nth(1)?.split('.').next()?.parse().ok()
}

impl Model {
    /// A new model with weights that depend only on the seed.
    pub fn new(cfg: ModelConfig, seed: u64, device: Device) -> Self {
        let mut rng = Rng::new(seed);
        let mut params = BTreeMap::new();
        let d = cfg.d;
        let scale = 0.02 / (2.0 * cfg.layers as f32).sqrt();
        let mut add = |name: String, shape: &[i64], std: f32, fill: f32| {
            let n = shape.iter().product::<i64>() as usize;
            let data = if std > 0.0 { rng.normal(n, std) } else { vec![fill; n] };
            params.insert(name, leaf(data, shape, device));
        };
        add("emb".into(), &[cfg.vocab, d], 0.02, 0.0);
        for l in 0..cfg.layers {
            let p = format!("blocks.{l}");
            add(format!("{p}.ln1.w"), &[d], 0.0, 1.0);
            add(format!("{p}.ln1.b"), &[d], 0.0, 0.0);
            add(format!("{p}.qkv.w"), &[d, 3 * d], 0.02, 0.0);
            add(format!("{p}.qkv.b"), &[3 * d], 0.0, 0.0);
            add(format!("{p}.proj.w"), &[d, d], scale, 0.0);
            add(format!("{p}.proj.b"), &[d], 0.0, 0.0);
            add(format!("{p}.ln2.w"), &[d], 0.0, 1.0);
            add(format!("{p}.ln2.b"), &[d], 0.0, 0.0);
            if cfg.moe_layers.contains(&l) {
                let (e, h) = (cfg.group_size as i64, cfg.expert_hidden);
                let g = format!("{p}.moe.groups.0");
                add(format!("{g}.w1"), &[e, d, h], 0.02, 0.0);
                add(format!("{g}.b1"), &[e, h], 0.0, 0.0);
                add(format!("{g}.w2"), &[e, h, d], scale, 0.0);
                add(format!("{g}.b2"), &[e, d], 0.0, 0.0);
                add(format!("{g}.router"), &[e, d], 0.02, 0.0);
            } else {
                add(format!("{p}.dense.fc1.w"), &[d, cfg.dense_hidden], 0.02, 0.0);
                add(format!("{p}.dense.fc1.b"), &[cfg.dense_hidden], 0.0, 0.0);
                add(format!("{p}.dense.fc2.w"), &[cfg.dense_hidden, d], scale, 0.0);
                add(format!("{p}.dense.fc2.b"), &[d], 0.0, 0.0);
            }
        }
        add("ln_f.w".into(), &[d], 0.0, 1.0);
        add("ln_f.b".into(), &[d], 0.0, 0.0);
        add("coarse".into(), &[1, d], 0.0, 0.0);
        let flags = Flags { enabled: vec![vec![true; cfg.group_size]], trial: vec![vec![false; cfg.group_size]],
                            group_enabled: vec![true] };
        Self::assemble(cfg, params, flags, device)
    }

    fn assemble(cfg: ModelConfig, params: BTreeMap<String, Tensor>, flags: Flags, device: Device) -> Self {
        let dh = cfg.d / cfg.heads;
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for t in 0..cfg.ctx {
            for i in 0..dh / 2 {
                let a = t as f64 / 10000f64.powf(2.0 * i as f64 / dh as f64);
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        let shape = [cfg.ctx, dh / 2];
        Self { cos: Tensor::from_slice(&cos).reshape(shape).to_device(device),
               sin: Tensor::from_slice(&sin).reshape(shape).to_device(device),
               half: device.is_cuda(), cfg, params, flags, device }
    }

    // ---- structure ---------------------------------------------------------
    pub fn p(&self, name: &str) -> &Tensor {
        self.params.get(name).unwrap_or_else(|| panic!("no parameter {name}"))
    }

    pub fn n_groups(&self) -> usize {
        self.flags.group_enabled.len()
    }

    pub fn sizes(&self) -> Vec<usize> {
        self.flags.enabled.iter().map(|g| g.len()).collect()
    }

    /// Names of the core plus one group, sorted. This is what a task trains.
    pub fn scope(&self, gid: usize) -> Vec<String> {
        self.params.keys().filter(|n| matches!(group_of(n), None) || group_of(n) == Some(gid)).cloned().collect()
    }

    pub fn count(&self) -> Count {
        let numel = |f: &dyn Fn(&str) -> bool| -> i64 {
            self.params.iter().filter(|(n, _)| f(n)).map(|(_, t)| t.numel() as i64).sum()
        };
        let core = numel(&|n| group_of(n).is_none());
        let expert = numel(&|n| group_of(n) == Some(0)) / self.sizes()[0] as i64;
        let experts: usize = self.sizes().iter().sum();
        Count { core, expert, experts, total: core + expert * experts as i64, per_token: core + self.cfg.top_k * expert }
    }

    /// The parameter count for a config and group sizes, without building the model.
    pub fn count_for(cfg: &ModelConfig, sizes: &[usize]) -> i64 {
        let (d, l, m) = (cfg.d, cfg.layers, cfg.moe_layers.len() as i64);
        let core = cfg.vocab * d + l * (4 * d * d + 4 * d) + (l - m) * (2 * d * cfg.dense_hidden + cfg.dense_hidden + d)
            + (2 * l + 1) * 2 * d + sizes.len() as i64 * d;
        let expert = m * (2 * d * cfg.expert_hidden + cfg.expert_hidden + 2 * d);
        core + sizes.iter().sum::<usize>() as i64 * expert
    }

    // ---- forward -----------------------------------------------------------
    fn h(&self, t: &Tensor) -> Tensor {
        if self.half { t.to_kind(Kind::BFloat16) } else { t.shallow_clone() }
    }

    fn lin(&self, x: &Tensor, name: &str) -> Tensor {
        x.matmul(&self.h(self.p(&format!("{name}.w")))) + self.h(self.p(&format!("{name}.b")))
    }

    fn norm(&self, x: &Tensor, name: &str) -> Tensor {
        x.layer_norm([self.cfg.d], Some(self.p(&format!("{name}.w"))), Some(self.p(&format!("{name}.b"))), 1e-5, false)
    }

    fn rope(&self, x: &Tensor, t: i64) -> Tensor {
        let s = x.size();
        let x = x.view([s[0], s[1], t, s[3] / 2, 2]);
        let (a, c) = (x.select(-1, 0), x.select(-1, 1));
        let (cos, sin) = (self.h(&self.cos.narrow(0, 0, t)), self.h(&self.sin.narrow(0, 0, t)));
        Tensor::stack(&[&a * &cos - &c * &sin, &a * &sin + &c * &cos], -1).flatten(-2, -1)
    }

    /// Scores of each group for each sequence. Switched-off groups are masked out.
    pub fn route(&self, tokens: &Tensor, masked: bool) -> Tensor {
        let pooled = self.p("emb").detach().index_select(0, &tokens.flatten(0, -1))
            .view([tokens.size()[0], tokens.size()[1], self.cfg.d]).mean_dim(1, false, F);
        let logits = pooled.matmul(&self.p("coarse").tr());
        if !masked {
            return logits;
        }
        let mask: Vec<f32> = self.flags.group_enabled.iter().map(|&on| if on { 0.0 } else { f32::NEG_INFINITY }).collect();
        logits + Tensor::from_slice(&mask).to_device(self.device)
    }

    /// Run one group on a batch. `trial_share` and `seed` only matter while training a
    /// trial expert: the seed decides which tokens it sees, the same way on every machine.
    pub fn forward(&self, tokens: &Tensor, gid: usize, trial_share: f64, seed: u64) -> Out {
        let (b, t) = tokens.size2().unwrap();
        let (d, nh) = (self.cfg.d, self.cfg.heads);
        let mut x = Tensor::embedding(self.p("emb"), tokens, -1, false, false);
        let mut balance = Tensor::zeros([], (F, self.device));
        let n_exp = self.flags.enabled[gid].len() as i64;
        let mut load = Tensor::zeros([n_exp], (F, self.device));
        for l in 0..self.cfg.layers {
            let p = format!("blocks.{l}");
            let hx = self.h(&self.norm(&x, &format!("{p}.ln1")));
            let qkv = self.lin(&hx, &format!("{p}.qkv")).view([b, t, 3, nh, d / nh]).permute([2, 0, 3, 1, 4]);
            let (q, k, v) = (self.rope(&qkv.get(0), t), self.rope(&qkv.get(1), t), qkv.get(2));
            let a = Tensor::scaled_dot_product_attention::<Tensor>(&q, &k, &v, None, 0.0, true, None, false);
            x = x + self.lin(&a.transpose(1, 2).reshape([b, t, d]), &format!("{p}.proj")).to_kind(F);
            let hf = self.norm(&x, &format!("{p}.ln2"));
            let y = if self.cfg.moe_layers.contains(&l) {
                let (y, bal, ld) = self.experts(&hf.view([b * t, d]), &format!("{p}.moe.groups.{gid}"), gid, trial_share,
                                               seed ^ (l as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                balance = balance + bal;
                load = load + ld;
                y.view([b, t, d])
            } else {
                let z = self.lin(&self.h(&hf), &format!("{p}.dense.fc1")).gelu("none");
                self.lin(&z, &format!("{p}.dense.fc2")).to_kind(F)
            };
            x = x + y;
        }
        let m = self.cfg.moe_layers.len() as f64;
        let logits = self.h(&self.norm(&x, "ln_f")).matmul(&self.h(self.p("emb")).tr()).to_kind(F);
        Out { logits, balance: balance / m, load: load / m }
    }

    fn experts(&self, xf: &Tensor, g: &str, gid: usize, trial_share: f64, seed: u64) -> (Tensor, Tensor, Tensor) {
        let (enabled, trial) = (&self.flags.enabled[gid], &self.flags.trial[gid]);
        let n = enabled.len() as i64;
        let on = enabled.iter().filter(|&&e| e).count() as i64;
        let logits = xf.matmul(&self.p(&format!("{g}.router")).tr());
        let mask: Vec<f32> = enabled.iter().map(|&e| if e { 0.0 } else { f32::NEG_INFINITY }).collect();
        let masked = &logits + Tensor::from_slice(&mask).to_device(self.device);
        let k = self.cfg.top_k.min(on);
        let (mut val, mut idx) = masked.topk(k, -1, true, true);
        if trial_share > 0.0 {
            if let Some(t) = trial.iter().position(|&x| x) {
                // A trial expert takes the last slot for a share of tokens.
                let mut rng = Rng::new(seed);
                let picks: Vec<bool> = (0..xf.size()[0]).map(|_| rng.unit() < trial_share).collect();
                let pick = Tensor::from_slice(&picks).to_device(self.device);
                let last_i = idx.select(1, k - 1).where_scalarother(&pick.logical_not(), t as i64);
                let last_v = logits.select(1, t as i64).where_self(&pick, &val.select(1, k - 1));
                idx = Tensor::cat(&[idx.narrow(1, 0, k - 1), last_i.unsqueeze(1)], 1);
                val = Tensor::cat(&[val.narrow(1, 0, k - 1), last_v.unsqueeze(1)], 1);
            }
        }
        let gates = val.softmax(-1, F);
        let xh = self.h(xf);
        let (w1, b1, w2, b2) = (self.p(&format!("{g}.w1")), self.p(&format!("{g}.b1")),
                                self.p(&format!("{g}.w2")), self.p(&format!("{g}.b2")));
        let mut out = Tensor::zeros(xf.size(), (F, self.device));
        for e in 0..n {
            let hit = idx.eq(e);
            let rows = hit.any_dim(-1, false).nonzero().squeeze_dim(-1);
            if rows.size()[0] == 0 {
                continue;
            }
            let gate = (&gates * hit.to_kind(F)).sum_dim_intlist(-1, true, F).index_select(0, &rows);
            let hid = (xh.index_select(0, &rows).matmul(&self.h(&w1.get(e))) + self.h(&b1.get(e))).gelu("none");
            let y = (hid.matmul(&self.h(&w2.get(e))) + self.h(&b2.get(e))).to_kind(F) * gate;
            out = out.index_add(0, &rows, &y);
        }
        let load = idx.select(1, 0).bincount(None::<Tensor>, n).to_kind(F) / xf.size()[0] as f64;
        let balance = (masked.softmax(-1, F).mean_dim(0, false, F) * &load).sum(F) * on as f64;
        (out, balance, load)
    }

    // ---- growth ------------------------------------------------------------
    fn moe_groups(&self, gid: usize) -> Vec<String> {
        self.cfg.moe_layers.iter().map(|l| format!("blocks.{l}.moe.groups.{gid}")).collect()
    }

    /// Add one trial expert to a group. The model's answers do not change.
    ///
    /// It starts as a noisy copy of expert `src` with a neutral router score.
    /// It is switched off for normal use and only sees a share of tokens in training.
    pub fn add_expert(&mut self, gid: usize, src: usize, seed: u64) -> Result<usize> {
        if self.sizes()[gid] >= self.cfg.max_group_size {
            bail!("group is full");
        }
        let mut rng = Rng::new(seed);
        for g in self.moe_groups(gid) {
            for part in PARTS {
                let name = format!("{g}.{part}");
                let old = self.p(&name).detach();
                let mut row = old.narrow(0, src as i64, 1).copy();
                if part == "router" {
                    row = row.zeros_like();
                } else {
                    let std = (row.std(true).double_value(&[]) as f32).max(1e-3) * 0.01;
                    let noise = Tensor::from_slice(&rng.normal(row.numel(), std)).reshape(row.size());
                    row = row + noise.to_device(self.device);
                }
                self.params.insert(name, Tensor::cat(&[old, row], 0).set_requires_grad(true));
            }
        }
        self.flags.enabled[gid].push(false);
        self.flags.trial[gid].push(true);
        Ok(self.sizes()[gid] - 1)
    }

    pub fn accept_expert(&mut self, gid: usize, idx: usize) {
        self.flags.enabled[gid][idx] = true;
        self.flags.trial[gid][idx] = false;
    }

    /// Drop an expert: a rejected trial, or one that is no longer used.
    pub fn remove_expert(&mut self, gid: usize, idx: usize) -> Result<()> {
        let keep: Vec<i64> = (0..self.sizes()[gid] as i64).filter(|&i| i != idx as i64).collect();
        let left = self.flags.enabled[gid].iter().enumerate().filter(|(i, &e)| *i != idx && e).count();
        if (left as i64) < self.cfg.top_k {
            bail!("a group needs at least top_k working experts");
        }
        let keep_t = Tensor::from_slice(&keep).to_device(self.device);
        for g in self.moe_groups(gid) {
            for part in PARTS {
                let name = format!("{g}.{part}");
                let new = self.p(&name).detach().index_select(0, &keep_t).set_requires_grad(true);
                self.params.insert(name, new);
            }
        }
        self.flags.enabled[gid].remove(idx);
        self.flags.trial[gid].remove(idx);
        Ok(())
    }

    /// Add a new group as a copy of an existing one. It starts switched off.
    pub fn add_group(&mut self, src: usize) -> usize {
        let new = self.n_groups();
        for (from, to) in self.moe_groups(src).into_iter().zip(self.moe_groups(new)) {
            for part in PARTS {
                let t = self.p(&format!("{from}.{part}")).detach().copy().set_requires_grad(true);
                self.params.insert(format!("{to}.{part}"), t);
            }
        }
        let coarse = self.p("coarse").detach();
        let row = coarse.narrow(0, src as i64, 1).copy();
        self.params.insert("coarse".into(), Tensor::cat(&[coarse, row], 0).set_requires_grad(true));
        self.flags.enabled.push(self.flags.enabled[src].clone());
        self.flags.trial.push(self.flags.trial[src].clone());
        self.flags.group_enabled.push(false);
        new
    }

    pub fn accept_group(&mut self, gid: usize) {
        self.flags.group_enabled[gid] = true;
    }

    // ---- files -------------------------------------------------------------
    /// Everything that defines the model: weights plus the flags, as named tensors.
    pub fn tensors(&self) -> BTreeMap<String, Tensor> {
        let mut out: BTreeMap<String, Tensor> =
            self.params.iter().map(|(n, t)| (n.clone(), t.detach().to_device(Device::Cpu))).collect();
        let meta = serde_json::to_vec(&Meta { config: self.cfg.clone(), flags: self.flags.clone() }).unwrap();
        out.insert(META.into(), Tensor::from_slice(&meta));
        out
    }

    pub fn hash(&self) -> [u8; 48] {
        crate::crypto::hash_tensors(&self.tensors())
    }

    pub fn save(&self, path: &str) -> Result<()> {
        let tmp = format!("{path}.tmp{}", std::process::id());
        let named: Vec<(String, Tensor)> = self.tensors().into_iter().collect();
        Tensor::write_safetensors(&named, &tmp)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: &str, device: Device) -> Result<Self> {
        let mut params = BTreeMap::new();
        let mut meta = None;
        for (name, t) in Tensor::read_safetensors(path)? {
            if name == META {
                meta = Some(serde_json::from_slice::<Meta>(&Vec::<u8>::try_from(&t)?)?);
            } else {
                params.insert(name, t.to_device(device).set_requires_grad(true));
            }
        }
        let meta = meta.ok_or_else(|| anyhow!("{path} is not an OSEI model file"))?;
        Ok(Self::assemble(meta.config, params, meta.flags, device))
    }
}
