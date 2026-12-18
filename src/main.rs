//! Command line: osei <command>.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{anyhow, bail, Result};
use osei::config::ModelConfig;
use osei::ledger::UNIT;
use osei::node::{Node, Params};
use osei::{app, bench, data, tokenizer, train};
use tch::Device;

const SAMPLE: &str = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt";
const HELP: &str = "OSEI V0 engine

Usage: osei [--home DIR] <command> [options]

  init     create a local network
             --preset full|small|tiny   model size (default small)
             --workers N                miners on this computer (default 2)
             --text FILE                train on your own text file
             --synthetic N              use N made-up tokens instead of text
             --intervals N --steps N --batch N
  mine     train, audit, merge and earn test coins
             --rounds N                 stop after N rounds (default: run until stopped)
             --grow                     add a trial expert now
  app      open the miner page with a Start mining button (--port N, default 8757)
  verify   replay the ledger and check the model
  status   show the current state
  bench    measure speed and repeatability (--preset full, --steps 12)

The network folder defaults to ~/.osei (or $OSEI_HOME).";

static STOP: OnceLock<Arc<AtomicBool>> = OnceLock::new();

extern "C" fn on_signal(_: i32) {
    if let Some(s) = STOP.get() {
        s.store(true, Ordering::Relaxed);
    }
}

struct Args(Vec<String>);

impl Args {
    fn flag(&mut self, name: &str) -> bool {
        match self.0.iter().position(|a| a == name) {
            Some(i) => { self.0.remove(i); true }
            None => false,
        }
    }
    fn value(&mut self, name: &str) -> Result<Option<String>> {
        match self.0.iter().position(|a| a == name) {
            Some(i) if i + 1 < self.0.len() => { self.0.remove(i); Ok(Some(self.0.remove(i))) }
            Some(_) => bail!("{name} needs a value"),
            None => Ok(None),
        }
    }
    fn num<T: std::str::FromStr>(&mut self, name: &str) -> Result<Option<T>> {
        self.value(name)?.map(|v| v.parse().map_err(|_| anyhow!("{name} needs a number"))).transpose()
    }
}

fn device() -> Device {
    train::deterministic();
    Device::cuda_if_available()
}

fn init(home: &str, a: &mut Args) -> Result<()> {
    if Node::open(home, Device::Cpu)?.net.is_some() {
        bail!("{home} already holds a network. Pick another folder with --home, or delete it first.");
    }
    let preset = a.value("--preset")?.unwrap_or_else(|| "small".into());
    let cfg = ModelConfig::preset(&preset).ok_or_else(|| anyhow!("unknown preset {preset}"))?;
    let workers = a.num("--workers")?.unwrap_or(2);
    let mut params = Params::default();
    if let Some(v) = a.num("--intervals")? { params.intervals = v }
    if let Some(v) = a.num("--steps")? { params.steps = v }
    if let Some(v) = a.num("--batch")? { params.batch = v }
    std::fs::create_dir_all(format!("{home}/data"))?;
    let tokens = format!("{home}/data/tokens.bin");
    if let Some(n) = a.num::<usize>("--synthetic")? {
        data::synthetic(&tokens, cfg.vocab as u64, n, 0)?;
    } else {
        let text = match a.value("--text")? {
            Some(t) => t,
            None => {
                let path = format!("{home}/data/sample.txt");
                if !std::path::Path::new(&path).exists() {
                    println!("Downloading a small open text sample (TinyStories, about 20 MB)...");
                    let part = format!("{path}.part");
                    let ok = std::process::Command::new("curl").args(["-fL", "--proto", "=https", "-o", &part, SAMPLE]).status()?.success();
                    if !ok {
                        bail!("download failed. Use --text FILE to train on your own text.");
                    }
                    std::fs::rename(&part, &path)?;
                }
                path
            }
        };
        let tok = format!("{home}/data/tokenizer.json");
        println!("Training the tokenizer...");
        tokenizer::train(&text, cfg.vocab as usize, &tok)?;
        println!("Encoding the text...");
        println!("  {} tokens", tokenizer::encode(&text, &tok, &tokens)?);
    }
    Node::open(home, Device::Cpu)?.init(cfg, workers, 0, params)?;
    println!("Ready. Network folder: {home}");
    Ok(())
}

fn mine(home: &str, a: &mut Args) -> Result<()> {
    let mut node = Node::open(home, device())?;
    if node.net.is_none() {
        bail!("Run 'osei init' first.");
    }
    // Two miners on one folder would break the ledger chain, so only one may run.
    let lock = std::fs::OpenOptions::new().create(true).write(true).open(format!("{home}/lock"))?;
    // SAFETY: a plain advisory lock on a file this process keeps open until it exits.
    if unsafe { libc::flock(std::os::fd::AsRawFd::as_raw_fd(&lock), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        bail!("another miner is already running on {home}");
    }
    STOP.set(node.stop.clone()).ok();
    // SAFETY: the handler only stores into an atomic flag.
    unsafe {
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
    }
    let rounds: u64 = a.num("--rounds")?.unwrap_or(0);
    if a.flag("--grow") && node.net.as_ref().unwrap().trial.is_none() {
        println!("Adding a trial expert.");
        let (mut model, corpus) = (node.load_model()?, node.corpus()?);
        node.start_trial(&mut model, &corpus)?;
    }
    let mut done = 0;
    while !node.stop.load(Ordering::Relaxed) && (rounds == 0 || done < rounds) {
        let Some(res) = node.run_round(None)? else { break };
        done += 1;
        let paid: u64 = res.paid.values().sum();
        println!("round {}: loss {:.4} -> {:.4}  merged={}  paid={} coins", res.round, res.loss_before, res.loss_after,
                 res.merged, paid as f64 / UNIT as f64);
    }
    let stopped = node.stop.load(Ordering::Relaxed);
    node.status(serde_json::json!({ "state": if stopped { "stopped" } else { "idle" } }));
    let mut s = node.summary()?;
    s.as_object_mut().map(|m| m.remove("live"));
    println!("{}", serde_json::to_string_pretty(&s)?);
    Ok(())
}

fn main() -> Result<()> {
    let mut a = Args(std::env::args().skip(1).collect());
    let home = match a.value("--home")? {
        Some(h) => h,
        None => std::env::var("OSEI_HOME").unwrap_or_else(|_| format!("{}/.osei", std::env::var("HOME").unwrap_or_else(|_| ".".into()))),
    };
    if a.0.is_empty() || a.flag("--help") || a.flag("-h") {
        println!("{HELP}");
        return Ok(());
    }
    let cmd = a.0.remove(0);
    match cmd.as_str() {
        "init" => init(&home, &mut a)?,
        "mine" => mine(&home, &mut a)?,
        "app" => app::serve(&home, a.num("--port")?.unwrap_or(8757))?,
        "verify" => {
            let st = Node::open(&home, Device::Cpu)?.verify()?;
            println!("Ledger and model are consistent.");
            println!("  minted {}  burned {}  carried over {}", st.minted as f64 / UNIT as f64, st.burned as f64 / UNIT as f64,
                     st.carry as f64 / UNIT as f64);
        }
        "status" => println!("{}", serde_json::to_string_pretty(&Node::open(&home, Device::Cpu)?.summary()?)?),
        "bench" => {
            let preset = a.value("--preset")?.unwrap_or_else(|| "full".into());
            let steps = a.num("--steps")?.unwrap_or(12);
            println!("{}", serde_json::to_string_pretty(&bench::bench(&preset, steps, 8)?)?);
        }
        other => bail!("unknown command '{other}'. Run 'osei --help'."),
    }
    if !a.0.is_empty() {
        bail!("unknown option: {}", a.0.join(" "));
    }
    Ok(())
}
