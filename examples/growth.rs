//! A growth experiment: train a very small model until it stops improving,
//! then watch whether a trial expert is accepted.
//!
//!   cargo run --release --example growth -- <folder> <tokens.bin> <vocab> <rounds>
use osei::config::ModelConfig;
use osei::node::{Node, Params};
use osei::train::deterministic;
use tch::Device;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        anyhow::bail!("usage: growth <folder> <tokens.bin> <vocab> <rounds>");
    }
    let (home, tokens, vocab, rounds): (&str, &str, i64, u64) = (&a[1], &a[2], a[3].parse()?, a[4].parse()?);
    deterministic();
    let mut node = Node::open(home, Device::cuda_if_available())?;
    if node.net.is_none() {
        std::fs::create_dir_all(format!("{home}/data"))?;
        std::fs::copy(tokens, format!("{home}/data/tokens.bin"))?;
        // Small on purpose, so it runs out of room quickly.
        let cfg = ModelConfig { vocab, d: 96, layers: 4, heads: 4, dense_hidden: 192, expert_hidden: 96,
                                moe_layers: vec![1, 3], ctx: 128, ..ModelConfig::full() };
        let params = Params { intervals: 4, steps: 50, batch: 32, lr_micro: 1000, gate_m: 128, ..Params::default() };
        node.init(cfg, 2, 0, params)?;
    }
    println!("round  loss     merged  lr/2^  experts  trial");
    while node.net.as_ref().unwrap().round < rounds {
        let Some(res) = node.run_round(None)? else { break };
        let net = node.net.as_ref().unwrap();
        let sizes = node.load_model()?.flags.enabled[0].iter().filter(|&&e| e).count();
        let trial = net.trial.as_ref().map(|t| format!("age {} gain {:+.5}", t.age, t.last_gain_micro as f64 / 1e6)).unwrap_or_default();
        println!("{:5}  {:.4}   {:5}   {:3}    {:3}      {}", res.round, res.loss_after, res.merged, net.lr_shift, sizes, trial);
        if let Some(e) = node.ledger.last("model").filter(|e| e.body["why"].as_str().unwrap_or("").starts_with("trial expert") && e.body["round"] == net.round) {
            if e.body["why"] != "trial expert trained" {
                println!("       -> {}: gain {:+.5}, after {} rounds, apart {:.3}", e.body["why"].as_str().unwrap_or(""),
                         e.body["gain_micro"].as_i64().unwrap_or(0) as f64 / 1e6, e.body["rounds"], e.body["apart_micro"].as_i64().unwrap_or(0) as f64 / 1e6);
            }
        }
    }
    let st = node.verify()?;
    println!("ledger ok: minted {} burned {}", st.minted / osei::ledger::UNIT, st.burned / osei::ledger::UNIT);
    Ok(())
}
