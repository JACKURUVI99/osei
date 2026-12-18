//! Every rule in docs/PLAN.md that can be tested, tested. Runs on a CPU.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Once;

use osei::config::ModelConfig;
use osei::crypto::{self, Keys};
use osei::data::{self, Corpus};
use osei::ledger::{canon, emission, split_pool, Ledger, UNIT};
use osei::model::Model;
use osei::node::{dequantize, quantize, read_json, read_tensors, robust_mean, write_json, write_tensors, Commit, Node, Params, Tensors};
use osei::rng::Rng;
use osei::train::{deterministic, improves, regresses, seq_losses, Task, Trainer};
use serde_json::json;
use tch::{Device, Kind, Tensor};

static DIRS: AtomicUsize = AtomicUsize::new(0);
static BASE: Once = Once::new();

fn tmp() -> String {
    let d = std::env::temp_dir().join(format!("osei-test-{}-{}", std::process::id(), DIRS.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&d).unwrap();
    d.to_string_lossy().to_string()
}

fn copy_dir(from: &str, to: &str) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let dst = format!("{to}/{}", e.file_name().to_string_lossy());
        if e.path().is_dir() { copy_dir(&e.path().to_string_lossy(), &dst) } else { std::fs::copy(e.path(), dst).map(|_| ()).unwrap() }
    }
}

fn test_params() -> Params {
    Params { intervals: 3, steps: 6, batch: 8, lr_micro: 3000, warmup: 5, gate_m: 48, ..Params::default() }
}

/// A fresh copy of a toy network: tiny model, 2 workers, made-up data.
fn node() -> Node {
    deterministic();
    let base = std::env::temp_dir().join(format!("osei-test-{}-base", std::process::id())).to_string_lossy().to_string();
    BASE.call_once(|| {
        std::fs::create_dir_all(format!("{base}/data")).unwrap();
        data::synthetic(&format!("{base}/data/tokens.bin"), 512, 120_000, 0).unwrap();
        Node::open(&base, Device::Cpu).unwrap().init(ModelConfig::tiny(), 2, 0, test_params()).unwrap();
    });
    let d = tmp();
    copy_dir(&base, &d);
    Node::open(&d, Device::Cpu).unwrap()
}

fn toy_tokens(n: i64, t: i64) -> Tensor {
    let mut rng = Rng::new(3);
    let v: Vec<i64> = (0..n * t).map(|_| rng.below(512) as i64).collect();
    Tensor::from_slice(&v).view([n, t])
}

fn max_diff(a: &Tensor, b: &Tensor) -> f64 {
    (a - b).abs().max().double_value(&[])
}

fn logits(m: &Model, x: &Tensor, gid: usize) -> Tensor {
    tch::no_grad(|| m.forward(x, gid, 0.0, 0).logits)
}

fn resign(commit: &mut Commit, k: &Keys) {
    commit.sig = hex::encode(k.sign(&canon(&commit.body)).unwrap());
}

// ---- model size --------------------------------------------------------------
#[test]
fn full_model_matches_the_plan() {
    let c = Model::new(ModelConfig::full(), 0, Device::Cpu).count();
    assert_eq!((c.core, c.expert, c.total, c.per_token), (50_103_552, 10_039_680, 90_262_272, 70_182_912));
    assert_eq!(Model::count_for(&ModelConfig::full(), &[4]), c.total);
}

#[test]
fn same_seed_gives_the_same_model() {
    let (a, b) = (Model::new(ModelConfig::tiny(), 7, Device::Cpu), Model::new(ModelConfig::tiny(), 7, Device::Cpu));
    assert_eq!(a.hash(), b.hash());
    assert_ne!(a.hash(), Model::new(ModelConfig::tiny(), 8, Device::Cpu).hash());
}

// ---- growth ------------------------------------------------------------------
#[test]
fn new_expert_changes_nothing_when_added() {
    let mut m = Model::new(ModelConfig::tiny(), 1, Device::Cpu);
    let x = toy_tokens(6, 24);
    let before = logits(&m, &x, 0);
    assert_eq!(m.add_expert(0, 2, 5).unwrap(), 4);
    assert_eq!(max_diff(&logits(&m, &x, 0), &before), 0.0);
}

#[test]
fn trial_expert_gets_tokens_and_learns_but_stays_unused() {
    let mut m = Model::new(ModelConfig::tiny(), 1, Device::Cpu);
    let x = toy_tokens(6, 24);
    let before = logits(&m, &x, 0);
    let idx = m.add_expert(0, 2, 5).unwrap() as i64;
    let out = m.forward(&x, 0, 0.5, 11);
    let names = ["blocks.1.moe.groups.0.w2", "blocks.1.moe.groups.0.router"];
    let grads = Tensor::run_backward(&[out.logits.sum(Kind::Float)], &[m.p(names[0]), m.p(names[1])], false, false);
    for g in &grads {
        assert!(g.get(idx).abs().sum(Kind::Double).double_value(&[]) > 0.0);
    }
    assert_eq!(max_diff(&logits(&m, &x, 0), &before), 0.0);
}

#[test]
fn accept_then_remove_keeps_the_file_loadable() {
    let mut m = Model::new(ModelConfig::tiny(), 1, Device::Cpu);
    let x = toy_tokens(6, 24);
    let before = logits(&m, &x, 0);
    let idx = m.add_expert(0, 2, 5).unwrap();
    m.accept_expert(0, idx);
    let path = format!("{}/m.safetensors", tmp());
    m.save(&path).unwrap();
    let mut m2 = Model::load(&path, Device::Cpu).unwrap();
    assert_eq!(m2.sizes(), vec![5]);
    assert_eq!(m2.hash(), m.hash());
    assert_eq!(max_diff(&logits(&m2, &x, 0), &logits(&m, &x, 0)), 0.0);
    m2.remove_expert(0, idx).unwrap();
    m2.save(&path).unwrap();
    let m3 = Model::load(&path, Device::Cpu).unwrap();
    assert_eq!(max_diff(&logits(&m3, &x, 0), &before), 0.0);
}

#[test]
fn new_group_changes_nothing_when_added() {
    let mut m = Model::new(ModelConfig::tiny(), 1, Device::Cpu);
    let x = toy_tokens(6, 24);
    let before = logits(&m, &x, 0);
    let g = m.add_group(0);
    assert_eq!(max_diff(&logits(&m, &x, 0), &before), 0.0);
    assert_eq!(max_diff(&logits(&m, &x, g), &before), 0.0);          // a copy gives the same answers
    let picked = Vec::<i64>::try_from(m.route(&x, true).argmax(-1, false)).unwrap();
    assert!(picked.iter().all(|&p| p == 0));                          // the new group is not used yet
    assert!(m.scope(g).iter().all(|n| !n.contains("groups.0.")));
}

#[test]
fn group_is_capped() {
    let mut m = Model::new(ModelConfig::tiny(), 1, Device::Cpu);
    for i in 0..4 {
        m.add_expert(0, 0, i).unwrap();
    }
    assert!(m.add_expert(0, 0, 9).is_err());
}

// ---- crypto ------------------------------------------------------------------
#[test]
fn hybrid_signature_needs_both_parts() {
    let k = Keys::generate().unwrap();
    let sig = k.sign(b"update").unwrap();
    assert_eq!((sig.len(), k.public().len()), (64 + 3309, 32 + 1952));
    assert!(crypto::verify(&k.public(), b"update", &sig));
    assert!(!crypto::verify(&k.public(), b"other", &sig));
    let other = Keys::generate().unwrap().sign(b"update").unwrap();
    assert!(!crypto::verify(&k.public(), b"update", &[&sig[..64], &other[64..]].concat()));   // ML-DSA part forged
    assert!(!crypto::verify(&k.public(), b"update", &[&other[..64], &sig[64..]].concat()));   // Ed25519 part forged
    assert!(!crypto::verify(&k.public(), b"update", &sig[..sig.len() - 1]));
}

#[test]
fn keys_survive_saving_and_are_private() {
    use std::os::unix::fs::PermissionsExt;
    let path = format!("{}/k.key", tmp());
    let k = Keys::load_or_create(&path).unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    assert!(crypto::verify(&k.public(), b"x", &Keys::load(&path).unwrap().sign(b"x").unwrap()));
}

#[test]
fn merkle_proofs() {
    for n in [1usize, 2, 5, 8, 9] {
        let leaves: Vec<[u8; 48]> = (0..n).map(|i| [i as u8; 48]).collect();
        let root = crypto::merkle_root(&leaves);
        for i in 0..n {
            let proof = crypto::merkle_proof(&leaves, i);
            assert!(crypto::merkle_verify(&root, i, &leaves[i], &proof));
            assert!(!crypto::merkle_verify(&root, i, &[b'x'; 48], &proof));
            assert!(!crypto::merkle_verify(&root, (i + 1) % n.max(2), &leaves[i], &proof));
        }
    }
}

/// Values made by the Python version (hashlib and the `cryptography` package, which uses OpenSSL).
#[test]
fn matches_the_python_reference() {
    let fx: serde_json::Value = serde_json::from_str(include_str!("fixtures.json")).unwrap();
    let mut t = Tensors::new();
    t.insert("a".into(), Tensor::from_slice(&[0f32, 1., 2., 3., 4., 5.]).view([2, 3]));
    t.insert("b".into(), Tensor::from_slice(&[-3i8, 0, 7]));
    t.insert("step".into(), Tensor::from_slice(&[42i64]));
    assert_eq!(hex::encode(crypto::hash_tensors(&t)), fx["hash_tensors"].as_str().unwrap());
    let leaves: Vec<[u8; 48]> = (0..5).map(|i| [i as u8; 48]).collect();
    assert_eq!(hex::encode(crypto::merkle_root(&leaves)), fx["merkle_root"].as_str().unwrap());
    let proof: Vec<(String, bool)> = serde_json::from_value(fx["merkle_proof_3"].clone()).unwrap();
    assert_eq!(crypto::merkle_proof(&leaves, 3), proof);
    let (public, sig) = (hex::decode(fx["public"].as_str().unwrap()).unwrap(), hex::decode(fx["sig"].as_str().unwrap()).unwrap());
    assert!(crypto::verify(&public, fx["msg"].as_str().unwrap().as_bytes(), &sig));       // a Python-made signature
    assert!(!crypto::verify(&public, b"something else", &sig));
    assert_eq!(crypto::address(&public), fx["address"].as_str().unwrap());
    for case in fx["split_pool"].as_array().unwrap() {
        let scores: BTreeMap<String, u128> = case["scores"].as_object().unwrap().iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().parse().unwrap())).collect();
        let want: BTreeMap<String, u64> = serde_json::from_value(case["out"].clone()).unwrap();
        assert_eq!(split_pool(case["pool"].as_u64().unwrap(), &scores), want);
    }
}

// ---- rewards -----------------------------------------------------------------
#[test]
fn payouts_are_exact() {
    let mut rng = Rng::new(0);
    for _ in 0..500 {
        let scores: BTreeMap<String, u128> = (0..1 + rng.below(8))
            .map(|i| (format!("w{i}"), if rng.below(3) == 0 { rng.below(1_000_000_000_000) as u128 } else { 0 })).collect();
        let pool = rng.below(10_000_000_000);
        let out = split_pool(pool, &scores);
        let total: u128 = scores.values().sum();
        assert_eq!(out.values().sum::<u64>(), if total > 0 { pool } else { 0 });
        assert!(scores.iter().all(|(k, &s)| s > 0 || out[k] == 0));
    }
}

#[test]
fn splitting_into_many_accounts_gains_nothing() {
    let m = |v: &[(&str, u128)]| -> BTreeMap<String, u128> { v.iter().map(|(k, s)| (k.to_string(), *s)).collect() };
    let one = split_pool(1_000_000_000, &m(&[("me", 600), ("rival", 400)]))["me"];
    let parts = split_pool(1_000_000_000, &m(&[("me1", 200), ("me2", 200), ("me3", 200), ("rival", 400)]));
    assert!((one as i64 - (parts["me1"] + parts["me2"] + parts["me3"]) as i64).abs() <= 3);
}

#[test]
fn supply_is_capped() {
    let total: u64 = (0..800).map(|r| emission(r, 50 * UNIT, 10)).sum();
    assert!(total <= 2 * 50 * UNIT * 10);
}

#[test]
fn honest_work_wins_when_stake_is_high_enough() {
    let (cost, reward) = (0.8, 1.0);
    for p in [1.0, 0.5, 0.1, 0.05] {
        let need = cost / p - reward;
        for c in [0.01, 0.3, 1.0] {
            for (stake, wins) in [(need + 0.01, true), (need - 0.01, false)] {
                let cheat = (1.0 - p * c) * reward - p * c * stake - (1.0 - c) * cost;
                assert_eq!(reward - cost > cheat, wins);
            }
        }
    }
}

// ---- gates -------------------------------------------------------------------
#[test]
fn clear_gain_passes_and_noise_does_not() {
    let mut rng = Rng::new(0);
    let old: Vec<f64> = (0..64).map(|_| 3.0 + rng.unit()).collect();
    let better: Vec<f64> = old.iter().map(|x| x - 0.05 - 0.01 * rng.unit()).collect();
    let noisy: Vec<f64> = old.iter().map(|x| x + 0.2 * (rng.unit() - 0.5)).collect();
    assert!(improves(&old, &better, 0.0));
    assert!(!improves(&old, &noisy, 0.0));
    assert!(regresses(&old, &old.iter().map(|x| x + 0.1 + 0.001 * rng.unit()).collect::<Vec<_>>(), 0.02));
    assert!(!regresses(&old, &old.iter().map(|x| x + 0.001 * rng.unit()).collect::<Vec<_>>(), 0.02));
}

#[test]
fn quantize_round_trip_and_robust_mean() {
    let (mut base, mut fin) = (Tensors::new(), Tensors::new());
    base.insert("a".into(), Tensor::zeros([1000], (Kind::Float, Device::Cpu)));
    fin.insert("a".into(), Tensor::linspace(-0.5, 0.5, 1000, (Kind::Float, Device::Cpu)));
    let q = quantize(&fin, &base);
    assert_eq!(q["a"].kind(), Kind::Int8);
    assert!(max_diff(&dequantize(&q, "a"), &fin["a"]) < 0.5 / 127.0);
    let ones = |x: f64| Tensor::ones([10], (Kind::Float, Device::Cpu)) * x;
    assert!(robust_mean(&[ones(1.0), ones(1.1), ones(0.9), ones(1e6)]).max().double_value(&[]) < 1.2);
}

// ---- a whole network ---------------------------------------------------------
#[test]
fn training_gives_the_same_bits_twice() {
    let run = || {
        let n = node();
        let (model, corpus) = (n.load_model().unwrap(), n.corpus().unwrap());
        let mut tr = Trainer::new(&model, n.make_task(0, "w").unwrap(), &corpus);
        tr.run(8, &|| false, &mut |_, _, _| {});
        tr.state_hash()
    };
    assert_eq!(run(), run());
}

#[test]
fn honest_round_merges_and_pays_the_whole_pool() {
    let mut n = node();
    let res = n.run_round(None).unwrap().unwrap();
    assert!(res.merged && res.loss_after < res.loss_before);
    assert!(res.workers.values().all(|w| w.ok));
    let st = n.verify().unwrap();
    assert_eq!((st.balances.values().sum::<u64>(), st.burned), (50 * UNIT, 0));
}

#[test]
fn stop_and_resume_gives_the_same_result() {
    let (mut a, mut b) = (node(), node());
    let k = a.keys("miner-0").unwrap();
    let task = a.make_task(0, &k.address()).unwrap();
    let whole = a.work(&task, &k).unwrap().unwrap();
    // Run b with the same task, but stop it part-way first.
    let kb = b.keys("miner-0").unwrap();
    let task_b = Task { worker: kb.address(), ..task.clone() };
    let d = format!("{}/rounds/0/{}", b.home, kb.address());
    {
        let (model, corpus) = (b.load_model().unwrap(), b.corpus().unwrap());
        let mut tr = Trainer::new(&model, task_b.clone(), &corpus);
        std::fs::create_dir_all(&d).unwrap();
        tr.save_state(&format!("{d}/state_0.safetensors")).unwrap();
        let mut hashes = vec![hex::encode(tr.state_hash())];
        tr.run(task.steps, &|| false, &mut |_, _, _| {});
        tr.save_state(&format!("{d}/state_1.safetensors")).unwrap();
        hashes.push(hex::encode(tr.state_hash()));
        write_json(&format!("{d}/hashes.json"), &hashes).unwrap();
        tr.run(3, &|| false, &mut |_, _, _| {});          // work that is lost when the miner stops
    }
    let resumed = b.work(&task_b, &kb).unwrap().unwrap();
    assert_eq!(resumed.body["root"], whole.body["root"]);
    assert_eq!(resumed.body["delta"], whole.body["delta"]);
}

fn audits(tamper: &dyn Fn(&Node, &Task, &mut Commit, &Keys)) -> Vec<(bool, String, usize)> {
    let mut n = node();
    let k = n.keys("miner-0").unwrap();
    let task = n.make_task(0, &k.address()).unwrap();
    let mut commit = n.work(&task, &k).unwrap().unwrap();
    tamper(&n, &task, &mut commit, &k);
    (0..12u8).map(|i| n.audit(&task, &commit, &[i; 32])).collect()
}

#[test]
fn honest_work_always_passes_audit() {
    let res = audits(&|_, _, _, _| {});
    assert!(res.iter().all(|r| r.0), "{res:?}");
    assert!(res.iter().map(|r| r.2).collect::<std::collections::BTreeSet<_>>().len() > 1);   // different intervals get picked
}

#[test]
fn faked_interval_is_caught_when_audited() {
    // The worker skips interval 1: it copies state 1 forward and commits to that.
    let res = audits(&|n, task, commit, k| {
        let d = format!("{}/rounds/{}/{}", n.home, task.round, task.worker);
        let mut st = read_tensors(&format!("{d}/state_1.safetensors")).unwrap();
        st.insert("step".into(), Tensor::from_slice(&[(2 * task.steps) as i64]));
        write_tensors(&st, &format!("{d}/state_2.safetensors")).unwrap();
        let mut hashes: Vec<String> = read_json(&format!("{d}/hashes.json")).unwrap();
        hashes[2] = hex::encode(crypto::hash_tensors(&st));
        write_json(&format!("{d}/hashes.json"), &hashes).unwrap();
        let leaves: Vec<[u8; 48]> = hashes.iter().map(|h| hex::decode(h).unwrap().try_into().unwrap()).collect();
        commit.body["root"] = json!(hex::encode(crypto::merkle_root(&leaves)));
        resign(commit, k);
    });
    let hit: Vec<bool> = res.iter().filter(|r| r.2 == 1 || r.2 == 2).map(|r| r.0).collect();
    let miss: Vec<bool> = res.iter().filter(|r| r.2 == 0).map(|r| r.0).collect();
    assert!(!hit.is_empty() && hit.iter().all(|ok| !ok), "{res:?}");     // caught whenever a touched interval is audited
    assert!(miss.iter().all(|ok| *ok), "{res:?}");                        // detection chance = share of intervals faked
}

#[test]
fn swapped_update_is_always_caught() {
    let res = audits(&|n, task, commit, k| {
        let path = format!("{}/rounds/{}/{}/delta.safetensors", n.home, task.round, task.worker);
        let mut delta = read_tensors(&path).unwrap();
        let name = delta.keys().find(|n| !n.ends_with("#scale")).unwrap().clone();
        let flipped = delta[&name].neg();
        delta.insert(name, flipped);
        write_tensors(&delta, &path).unwrap();
        commit.body["delta"] = json!(hex::encode(crypto::hash_tensors(&delta)));
        resign(commit, k);
    });
    assert!(res.iter().all(|r| !r.0), "{res:?}");
}

#[test]
fn forged_commitment_is_rejected() {
    let res = audits(&|_, _, commit, _| commit.body["tokens"] = json!(999_999_999u64));   // signature no longer fits
    assert!(res.iter().all(|r| !r.0));
    let res = audits(&|_, _, commit, k| { commit.body["tokens"] = json!(999_999_999u64); resign(commit, k) });   // re-signed lie
    assert!(res.iter().all(|r| !r.0));
}

#[test]
fn cheater_is_slashed_and_earns_nothing() {
    let mut n = node();
    let cheat = |n: &Node, w: usize, task: &Task, commit: &mut Commit, k: &Keys| {
        if w == 1 {
            let path = format!("{}/rounds/{}/{}/delta.safetensors", n.home, task.round, task.worker);
            let mut delta = read_tensors(&path).unwrap();
            for name in delta.keys().filter(|n| !n.ends_with("#scale")).cloned().collect::<Vec<_>>() {
                let big = delta[&name].full_like(127);
                delta.insert(name, big);
            }
            write_tensors(&delta, &path).unwrap();
            commit.body["delta"] = json!(hex::encode(crypto::hash_tensors(&delta)));
            resign(commit, k);
        }
    };
    let res = n.run_round(Some(&cheat)).unwrap().unwrap();
    let (good, bad) = (n.keys("miner-0").unwrap().address(), n.keys("miner-1").unwrap().address());
    let st = n.verify().unwrap();
    assert!(!res.workers[&bad].ok && res.merged);
    assert_eq!((st.stakes[&bad], st.burned), (0, 100 * UNIT));
    assert_eq!(st.balances.get(&bad).copied().unwrap_or(0), 0);
    assert_eq!(st.balances[&good], 50 * UNIT);
}

#[test]
fn copied_update_earns_nothing() {
    let mut n = node();
    // Both workers get the same shard and seed, so the second update is a copy of the first.
    let first = n.make_task(0, "x").unwrap();
    for w in 0..2 {
        let k = n.keys(&format!("miner-{w}")).unwrap();
        let d = format!("{}/rounds/0/{}", n.home, k.address());
        std::fs::create_dir_all(&d).unwrap();
        write_json(&format!("{d}/task.json"), &Task { id: format!("r0-w{w}"), worker: k.address(), ..first.clone() }).unwrap();
    }
    let res = n.run_round(None).unwrap().unwrap();
    let mut uniq: Vec<bool> = res.workers.values().map(|w| w.unique).collect();
    uniq.sort();
    assert_eq!(uniq, vec![false, true]);
    let mut bal: Vec<u64> = n.verify().unwrap().balances.values().copied().collect();
    bal.sort();
    assert_eq!(bal, vec![0, 50 * UNIT]);
}

#[test]
fn tampered_ledger_is_detected() {
    let mut n = node();
    n.run_round(None).unwrap();
    let path = format!("{}/ledger.jsonl", n.home);
    let text = std::fs::read_to_string(&path).unwrap();
    let mut lines: Vec<String> = text.lines().map(String::from).collect();
    let mut e: serde_json::Value = serde_json::from_str(lines.last().unwrap()).unwrap();
    let addr = e["body"]["amounts"].as_object().unwrap().keys().next().unwrap().clone();
    e["body"]["amounts"][&addr] = json!(e["body"]["amounts"][&addr].as_u64().unwrap() + 1);
    *lines.last_mut().unwrap() = e.to_string();
    std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    assert!(Ledger::open(&path).unwrap().state().is_err());
}

#[test]
fn round_cannot_be_paid_twice() {
    let mut n = node();
    n.run_round(None).unwrap();
    let again = n.ledger.last("payout").unwrap().body.clone();
    let val = n.keys("validator").unwrap();
    n.ledger.append("payout", again, &val).unwrap();
    assert!(n.ledger.state().is_err());
}

#[test]
fn crash_after_payout_does_not_replay_the_round() {
    let mut n = node();
    n.run_round(None).unwrap();
    n.net.as_mut().unwrap().round = 0;                 // as if the note of the round was never written
    assert_eq!(n.run_round(None).unwrap().unwrap().round, 1);
    assert_eq!(n.verify().unwrap().balances.values().sum::<u64>(), 100 * UNIT);
}

#[test]
fn crash_after_merge_does_not_punish_honest_miners() {
    let mut n = node();
    n.run_round(None).unwrap();
    // Pretend the program died after the merge was recorded but before the payout:
    // drop the payout entry, and leave round 0's task files behind with the old starting model.
    let path = format!("{}/ledger.jsonl", n.home);
    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines.last().unwrap().contains("\"type\":\"payout\""));
    std::fs::write(&path, lines[..lines.len() - 1].join("\n") + "\n").unwrap();
    let mut n = Node::open(&n.home, Device::Cpu).unwrap();
    let res = n.run_round(None).unwrap().unwrap();
    assert_eq!(res.round, 0);
    assert!(res.workers.values().all(|w| w.ok), "{:?}", res.workers);
    let st = n.verify().unwrap();
    assert_eq!(st.burned, 0);
    assert!(st.stakes.values().all(|&s| s == 100 * UNIT));
}

#[test]
fn rejected_trial_is_not_retried_straight_away() {
    let mut n = node();
    let (model, corpus) = (n.load_model().unwrap(), n.corpus().unwrap());
    let net = n.net.as_mut().unwrap();
    net.history = vec![2.0; 6];
    net.last_merged = true;
    net.round = 6;
    let ready = n.want_growth(&model, &corpus);
    n.net.as_mut().unwrap().next_trial_round = 14;
    assert!(!n.want_growth(&model, &corpus));
    n.net.as_mut().unwrap().round = 14;
    assert_eq!(n.want_growth(&model, &corpus), ready);
}

#[test]
fn swapped_model_file_is_detected() {
    let mut n = node();
    n.run_round(None).unwrap();
    let m = n.load_model().unwrap();
    tch::no_grad(|| { let _ = m.p("emb").get(0).get(0).fill_(9.0); });
    m.save(&n.model_path(n.net.as_ref().unwrap().version)).unwrap();
    assert!(n.verify().is_err());
}

#[test]
fn trial_expert_is_added_trained_tested_and_settled() {
    let mut n = node();
    n.net.as_mut().unwrap().params.trial_rounds = 1;
    n.net.as_mut().unwrap().params.trial_max_rounds = 1;
    n.run_round(None).unwrap();
    let corpus = n.corpus().unwrap();
    let seqs = corpus.gate_set(16);
    let mut m = n.load_model().unwrap();
    let before = seq_losses(&m, &seqs, None);
    let idx = n.start_trial(&mut m, &corpus).unwrap();
    let fresh = n.load_model().unwrap();
    assert_eq!(fresh.sizes(), vec![5]);
    assert_eq!(seq_losses(&fresh, &seqs, None), before);                 // nothing changed
    let w0 = fresh.p("blocks.1.moe.groups.0.w2").get(idx as i64).copy();
    n.run_round(None).unwrap();                                          // trains the trial expert, then decides
    assert!(n.net.as_ref().unwrap().trial.is_none());
    let last = n.ledger.last("model").unwrap().body.clone();
    let sizes = n.load_model().unwrap().sizes();
    assert!((sizes == vec![5] && last["why"] == "trial expert accepted") || (sizes == vec![4] && last["why"] == "trial expert removed"), "{last}");
    assert!(n.ledger.entries.iter().any(|e| e.body["why"] == "merge" || e.body["why"] == "trial expert trained"));
    let _ = w0;
    n.verify().unwrap();
}

#[test]
fn trial_expert_trains_even_when_the_merge_is_refused() {
    let mut n = node();
    n.run_round(None).unwrap();
    let corpus = n.corpus().unwrap();
    let seqs = corpus.gate_set(16);
    let mut m = n.load_model().unwrap();
    let idx = n.start_trial(&mut m, &corpus).unwrap() as i64;
    let before = seq_losses(&m, &seqs, None);
    let w0 = m.p("blocks.1.moe.groups.0.w2").get(idx).copy();
    n.net.as_mut().unwrap().params.tolerance_micro = -10_000_000;      // every merge is refused
    n.net.as_mut().unwrap().params.trial_rounds = 9;
    let res = n.run_round(None).unwrap().unwrap();
    assert!(!res.merged);
    let m1 = n.load_model().unwrap();
    assert!(max_diff(&m1.p("blocks.1.moe.groups.0.w2").get(idx), &w0) > 0.0);     // the trial expert learned
    assert_eq!(seq_losses(&m1, &seqs, None), before);                             // answers did not change
    assert_eq!(n.ledger.last("model").unwrap().body["why"], "trial expert trained");
    n.verify().unwrap();
}

#[test]
fn trial_expert_is_tested_again_until_it_passes_or_runs_out_of_rounds() {
    let mut n = node();
    {
        let p = &mut n.net.as_mut().unwrap().params;
        p.trial_rounds = 1;
        p.trial_max_rounds = 3;
    }
    let corpus = n.corpus().unwrap();
    let mut m = n.load_model().unwrap();
    n.start_trial(&mut m, &corpus).unwrap();
    let mut settled_after = 0;
    for round in 1..=3 {
        n.run_round(None).unwrap();
        match &n.net.as_ref().unwrap().trial {
            Some(t) => assert_eq!(t.age, round),             // still on trial, still switched off
            None => { settled_after = round; break }
        }
        assert_eq!(n.load_model().unwrap().flags.enabled[0], vec![true, true, true, true, false]);
    }
    assert!(settled_after >= 1, "the trial must end by round 3");
    let last = n.ledger.last("model").unwrap().body.clone();
    assert_eq!(last["rounds"], settled_after);
    assert!(last["apart_micro"].as_i64().unwrap() > 0);
    if last["why"] == "trial expert removed" {
        assert_eq!(settled_after, 3);                         // it got every round it was promised
    }
    n.verify().unwrap();
}

#[test]
fn trial_expert_learns_faster_than_the_settled_model() {
    let moved = |trial_lr: u64| {
        let mut n = node();
        let corpus = n.corpus().unwrap();
        let mut m = n.load_model().unwrap();
        let idx = n.start_trial(&mut m, &corpus).unwrap() as i64;
        let task = Task { lr_micro: 100, trial_lr_micro: trial_lr, seed: 7, ..n.make_task(0, "w").unwrap() };
        let name = "blocks.1.moe.groups.0.w2";
        let (own0, other0) = (m.p(name).get(idx).copy(), m.p(name).get(0).copy());
        let mut tr = Trainer::new(&m, task, &corpus);
        tr.run(8, &|| false, &mut |_, _, _| {});
        let hash = tr.state_hash();
        ((&m.p(name).get(idx) - own0).norm().double_value(&[]), (&m.p(name).get(0) - other0).norm().double_value(&[]), hash)
    };
    let (slow, other_a, _) = moved(0);
    let (fast, other_b, h1) = moved(3000);
    assert!(fast > 5.0 * slow, "{fast} vs {slow}");
    assert!((other_a - other_b).abs() < 0.5 * other_a.max(1e-9));   // the other experts keep the small rate
    assert_eq!(moved(3000).2, h1);                                    // and the run still repeats bit for bit
}

#[test]
fn learning_rate_recovers_after_steady_progress() {
    let mut n = node();
    {
        let net = n.net.as_mut().unwrap();
        net.lr_shift = 1;
        net.params.lr_recover_after = 2;
    }
    assert!(n.run_round(None).unwrap().unwrap().merged);
    assert_eq!(n.net.as_ref().unwrap().lr_shift, 1);
    assert!(n.run_round(None).unwrap().unwrap().merged);
    assert_eq!(n.net.as_ref().unwrap().lr_shift, 0);
}

#[test]
fn refused_merge_clears_the_momentum() {
    let mut n = node();
    n.run_round(None).unwrap();
    let path = n.p("model/outer.safetensors");
    if !std::path::Path::new(&path).exists() {
        let mut t = Tensors::new();
        t.insert("emb".into(), Tensor::zeros([2], (Kind::Float, Device::Cpu)));
        write_tensors(&t, &path).unwrap();
    }
    n.net.as_mut().unwrap().params.tolerance_micro = -10_000_000;
    assert!(!n.run_round(None).unwrap().unwrap().merged);
    assert!(!std::path::Path::new(&path).exists());
}

#[test]
fn a_fast_row_does_not_blur_the_others() {
    let (mut base, mut fin) = (Tensors::new(), Tensors::new());
    base.insert("w".into(), Tensor::zeros([2, 100], (Kind::Float, Device::Cpu)));
    let small = Tensor::linspace(-0.001, 0.001, 100, (Kind::Float, Device::Cpu));
    let big = Tensor::linspace(-1.0, 1.0, 100, (Kind::Float, Device::Cpu));
    fin.insert("w".into(), Tensor::stack(&[&small, &big], 0));
    let q = quantize(&fin, &base);
    let back = dequantize(&q, "w");
    assert!(max_diff(&back.get(0), &small) < 0.001 / 127.0);     // the quiet row keeps its detail
    assert!(max_diff(&back.get(1), &big) < 1.0 / 127.0);
}

#[test]
fn bad_merge_is_rolled_back_and_pool_carries_over() {
    let mut n = node();
    n.net.as_mut().unwrap().params.tolerance_micro = -10_000_000;      // every candidate counts as a regression
    let res = n.run_round(None).unwrap().unwrap();
    assert!(!res.merged);
    assert_eq!(n.net.as_ref().unwrap().version, 0);
    let st = n.verify().unwrap();
    assert_eq!((st.balances.values().sum::<u64>(), st.carry), (0, 50 * UNIT));
    assert_eq!(n.net.as_ref().unwrap().lr_shift, 1);                   // next round takes smaller steps
    assert_eq!(n.make_task(0, "w").unwrap().lr_micro, 1500);
    n.net.as_mut().unwrap().params.tolerance_micro = 20_000;
    n.run_round(None).unwrap();
    assert_eq!(n.verify().unwrap().balances.values().sum::<u64>(), 100 * UNIT);
}

#[test]
fn growth_waits_while_the_learning_rate_is_still_falling() {
    let mut n = node();
    let (model, corpus) = (n.load_model().unwrap(), n.corpus().unwrap());
    let net = n.net.as_mut().unwrap();
    net.history = vec![2.0, 2.0, 2.0, 2.0, 2.0];       // a flat stretch
    net.last_merged = false;
    net.lr_shift = 1;
    assert!(!n.want_growth(&model, &corpus));           // smaller steps have not been tried yet
    n.net.as_mut().unwrap().lr_shift = 6;
    let _ = n.want_growth(&model, &corpus);             // now only the load check decides
    n.net.as_mut().unwrap().history = vec![3.0, 2.5, 2.0, 1.5, 1.0];
    assert!(!n.want_growth(&model, &corpus));           // still improving fast: no growth
}

#[test]
fn corpus_batches_are_repeatable_and_held_back_data_is_separate() {
    let n = node();
    let c: Corpus = n.corpus().unwrap();
    assert_eq!(c.batch(1, &[0], 5, 9, 8), c.batch(1, &[0], 5, 9, 8));
    assert_ne!(c.batch(1, &[0], 5, 9, 8), c.batch(1, &[0], 5, 10, 8));
    assert_eq!(c.suites(8).len(), 3);
}
