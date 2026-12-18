//! A hash-chained, signed ledger of test coins.
//!
//! Every entry points at the hash of the one before it and is signed by the
//! validator. Balances are never stored: they are replayed from the entries.
//! All amounts are whole units (1 coin = 100,000,000 units). No fractions
//! are ever written to the ledger.
use std::collections::BTreeMap;
use std::io::Write;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::crypto::{self, Keys};

pub const UNIT: u64 = 100_000_000;

pub fn zero() -> String {
    "00".repeat(48)
}

/// JSON with sorted keys and no spaces, so the same data always gives the same bytes.
pub fn canon(v: &Value) -> Vec<u8> {
    fn write(v: &Value, out: &mut String) {
        match v {
            Value::Object(m) => {
                let mut keys: Vec<&String> = m.keys().collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&Value::String((*k).clone()).to_string());
                    out.push(':');
                    write(&m[*k], out);
                }
                out.push('}');
            }
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write(x, out);
                }
                out.push(']');
            }
            other => out.push_str(&other.to_string()),
        }
    }
    let mut s = String::new();
    write(v, &mut s);
    s.into_bytes()
}

/// Share `pool` units by score. Exact: the parts always add up to the pool.
///
/// Uses largest-remainder rounding. If every score is zero nobody is paid
/// and the caller carries the pool over.
pub fn split_pool(pool: u64, scores: &BTreeMap<String, u128>) -> BTreeMap<String, u64> {
    let total: u128 = scores.values().sum();
    if total == 0 {
        return scores.keys().map(|k| (k.clone(), 0)).collect();
    }
    let mut out: BTreeMap<String, u64> =
        scores.iter().map(|(k, s)| (k.clone(), (pool as u128 * s / total) as u64)).collect();
    let left = pool - out.values().sum::<u64>();
    let mut order: Vec<&String> = scores.keys().collect();
    order.sort_by(|a, b| {
        let (ra, rb) = (pool as u128 * scores[*a] % total, pool as u128 * scores[*b] % total);
        rb.cmp(&ra).then(a.cmp(b))
    });
    for k in order.into_iter().take(left as usize) {
        *out.get_mut(k).unwrap() += 1;
    }
    out
}

/// Reward for a round. It halves every `halving` rounds.
pub fn emission(round: u64, start: u64, halving: u64) -> u64 {
    let n = round / halving.max(1);
    if n < 64 { start >> n } else { 0 }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry {
    pub i: u64,
    pub prev: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub body: Value,
    pub signer: String,
    pub sig: String,
    pub hash: String,
}

impl Entry {
    fn core(&self) -> Value {
        json!({ "i": self.i, "prev": self.prev, "type": self.kind, "body": self.body, "signer": self.signer })
    }
}

#[derive(Debug, Default)]
pub struct State {
    pub balances: BTreeMap<String, u64>,
    pub stakes: BTreeMap<String, u64>,
    pub carry: u64,
    pub minted: u64,
    pub burned: u64,
    pub next_round: u64,
}

pub struct Ledger {
    path: String,
    pub entries: Vec<Entry>,
}

impl Ledger {
    pub fn open(path: &str) -> Result<Self> {
        let mut entries = Vec::new();
        if let Ok(text) = std::fs::read_to_string(path) {
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                entries.push(serde_json::from_str(line)?);
            }
        }
        Ok(Self { path: path.to_string(), entries })
    }

    pub fn head(&self) -> String {
        self.entries.last().map(|e| e.hash.clone()).unwrap_or_else(zero)
    }

    pub fn append(&mut self, kind: &str, body: Value, keys: &Keys) -> Result<&Entry> {
        let mut e = Entry { i: self.entries.len() as u64, prev: self.head(), kind: kind.into(), body,
                            signer: hex::encode(keys.public()), sig: String::new(), hash: String::new() };
        e.sig = hex::encode(keys.sign(&canon(&e.core()))?);
        e.hash = hex::encode(crypto::sha384(&[&canon(&e.core()), e.sig.as_bytes()]));
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        writeln!(f, "{}", serde_json::to_string(&e)?)?;
        f.sync_all()?;
        self.entries.push(e);
        Ok(self.entries.last().unwrap())
    }

    /// Replay every entry. Fails if the chain, a signature or a rule is broken.
    pub fn state(&self) -> Result<State> {
        let mut st = State::default();
        let (mut prev, mut validator) = (zero(), None::<String>);
        let (mut start, mut halving) = (0u64, 1u64);
        for (i, e) in self.entries.iter().enumerate() {
            if e.i != i as u64 || e.prev != prev {
                bail!("entry {i}: chain is broken");
            }
            let (signer, sig) = (hex::decode(&e.signer)?, hex::decode(&e.sig)?);
            if !crypto::verify(&signer, &canon(&e.core()), &sig) {
                bail!("entry {i}: bad signature");
            }
            if hex::encode(crypto::sha384(&[&canon(&e.core()), e.sig.as_bytes()])) != e.hash {
                bail!("entry {i}: bad hash");
            }
            match &validator {
                None => validator = Some(e.signer.clone()),
                Some(v) if v != &e.signer => bail!("entry {i}: not signed by the validator"),
                _ => {}
            }
            let b = &e.body;
            let num = |k: &str| b[k].as_u64().ok_or_else(|| anyhow::anyhow!("entry {i}: {k} must be a whole number"));
            let text = |k: &str| b[k].as_str().map(String::from).ok_or_else(|| anyhow::anyhow!("entry {i}: no {k}"));
            match e.kind.as_str() {
                "genesis" => {
                    if i != 0 {
                        bail!("genesis must be first");
                    }
                    start = b["params"]["emission"].as_u64().unwrap_or(0);
                    halving = b["params"]["halving"].as_u64().unwrap_or(1);
                }
                "register" => {
                    *st.stakes.entry(text("address")?).or_default() += num("stake")?;
                    st.minted += num("stake")?;
                }
                "slash" => {
                    let s = st.stakes.entry(text("address")?).or_default();
                    let amount = num("amount")?.min(*s);
                    *s -= amount;
                    st.burned += amount;
                }
                "payout" => {
                    if num("round")? != st.next_round {
                        bail!("entry {i}: round {} is paid out of order or twice", num("round")?);
                    }
                    st.next_round += 1;
                    let pool = emission(num("round")?, start, halving) + st.carry;
                    let amounts = b["amounts"].as_object().ok_or_else(|| anyhow::anyhow!("entry {i}: no amounts"))?;
                    let mut paid = 0u64;
                    for (addr, v) in amounts {
                        let v = v.as_u64().ok_or_else(|| anyhow::anyhow!("entry {i}: bad amount"))?;
                        paid += v;
                        *st.balances.entry(addr.clone()).or_default() += v;
                    }
                    if paid != 0 && paid != pool {
                        bail!("entry {i}: payout does not match the pool");
                    }
                    st.minted += pool - st.carry;
                    st.carry = pool - paid;
                }
                _ => {}
            }
            prev = e.hash.clone();
        }
        let held = st.balances.values().sum::<u64>() + st.stakes.values().sum::<u64>() + st.carry;
        if held != st.minted - st.burned {
            bail!("supply does not add up");
        }
        Ok(st)
    }

    pub fn last(&self, kind: &str) -> Option<&Entry> {
        self.entries.iter().rev().find(|e| e.kind == kind)
    }
}
