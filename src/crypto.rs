//! Hashing, Merkle trees and post-quantum hybrid signatures.
//!
//! A signature is Ed25519 plus ML-DSA-65 (NIST FIPS 204). Both must be valid,
//! so breaking one of the two is not enough to forge.
use std::collections::BTreeMap;
use std::io::Write;

use anyhow::{anyhow, bail, Result};
use ed25519_dalek::{Signer as _, Verifier as _};
use fips204::ml_dsa_65;
use fips204::traits::{SerDes, Signer as _, Verifier as _};
use sha2::{Digest, Sha384};
use tch::{Device, Kind, Tensor};

pub type Hash = [u8; 48];
pub const ED_SIG: usize = 64;
pub const ED_PUB: usize = 32;
pub const PQ_SIG: usize = 3309;
pub const PQ_PUB: usize = 1952;
const PQ_SK: usize = 4032;

pub fn sha384(parts: &[&[u8]]) -> Hash {
    let mut h = Sha384::new();
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Float => "torch.float32",
        Kind::Double => "torch.float64",
        Kind::Int64 => "torch.int64",
        Kind::Int8 => "torch.int8",
        Kind::Uint8 => "torch.uint8",
        Kind::Bool => "torch.bool",
        _ => "other",
    }
}

/// One hash for a set of named tensors. Name, type, shape and every byte count.
pub fn hash_tensors(tensors: &BTreeMap<String, Tensor>) -> Hash {
    let mut h = Sha384::new();
    for (name, t) in tensors {
        let t = t.detach().to_device(Device::Cpu).contiguous();
        let dims: Vec<String> = t.size().iter().map(|d| d.to_string()).collect();
        let shape = if dims.len() == 1 { format!("({},)", dims[0]) } else { format!("({})", dims.join(", ")) };
        h.update(format!("{name}|{}|{shape}|", kind_name(t.kind())).as_bytes());
        let mut bytes = vec![0u8; t.numel() * t.kind().elt_size_in_bytes()];
        t.copy_data_u8(&mut bytes, t.numel());
        h.update(&bytes);
    }
    h.finalize().into()
}

// ---- Merkle tree -----------------------------------------------------------
fn leaf(i: usize, data: &[u8]) -> Hash {
    sha384(&[&[0u8], &(i as u64).to_be_bytes(), data])
}

fn levels(leaves: &[Hash]) -> Vec<Vec<Hash>> {
    let mut levels = vec![leaves.iter().enumerate().map(|(i, d)| leaf(i, d)).collect::<Vec<_>>()];
    while levels.last().unwrap().len() > 1 {
        let cur = levels.last().unwrap();
        let next = cur.chunks(2).map(|c| if c.len() == 2 { sha384(&[&[1u8], &c[0], &c[1]]) } else { c[0] }).collect();
        levels.push(next);
    }
    levels
}

pub fn merkle_root(leaves: &[Hash]) -> Hash {
    levels(leaves).last().unwrap()[0]
}

/// The sibling hashes from a leaf up to the root. The flag says if the sibling is on the left.
pub fn merkle_proof(leaves: &[Hash], index: usize) -> Vec<(String, bool)> {
    let lv = levels(leaves);
    let (mut proof, mut i) = (Vec::new(), index);
    for level in &lv[..lv.len() - 1] {
        let sib = i ^ 1;
        if sib < level.len() {
            proof.push((hex::encode(level[sib]), sib < i));
        }
        i /= 2;
    }
    proof
}

pub fn merkle_verify(root: &Hash, index: usize, data: &[u8], proof: &[(String, bool)]) -> bool {
    let mut node = leaf(index, data);
    for (sib, left) in proof {
        let Ok(sib) = hex::decode(sib) else { return false };
        node = if *left { sha384(&[&[1u8], &sib, &node]) } else { sha384(&[&[1u8], &node, &sib]) };
    }
    &node == root
}

// ---- hybrid keys -----------------------------------------------------------
/// An Ed25519 key and an ML-DSA-65 key used together.
pub struct Keys {
    ed: ed25519_dalek::SigningKey,
    pq: ml_dsa_65::PrivateKey,
    pq_pub: ml_dsa_65::PublicKey,
}

impl Keys {
    pub fn generate() -> Result<Self> {
        let mut seed = [0u8; 32];
        getrandom::getrandom(&mut seed).map_err(|e| anyhow!("no randomness: {e}"))?;
        let (pq_pub, pq) = ml_dsa_65::try_keygen().map_err(|e| anyhow!(e))?;
        Ok(Self { ed: ed25519_dalek::SigningKey::from_bytes(&seed), pq, pq_pub })
    }

    pub fn public(&self) -> Vec<u8> {
        let mut out = self.ed.verifying_key().to_bytes().to_vec();
        out.extend_from_slice(&self.pq_pub.clone().into_bytes());
        out
    }

    pub fn address(&self) -> String {
        address(&self.public())
    }

    pub fn sign(&self, msg: &[u8]) -> Result<Vec<u8>> {
        let mut out = self.ed.sign(msg).to_bytes().to_vec();
        out.extend_from_slice(&self.pq.try_sign(msg, &[]).map_err(|e| anyhow!(e))?);
        Ok(out)
    }

    /// Save the private keys. Only the owner may read the file.
    pub fn save(&self, path: &str) -> Result<()> {
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)?;
        f.write_all(&self.ed.to_bytes())?;
        f.write_all(&self.pq.clone().into_bytes())?;
        f.write_all(&self.pq_pub.clone().into_bytes())?;
        Ok(())
    }

    pub fn load(path: &str) -> Result<Self> {
        let raw = std::fs::read(path)?;
        if raw.len() != 32 + PQ_SK + PQ_PUB {
            bail!("{path} is not an OSEI key file");
        }
        let ed = ed25519_dalek::SigningKey::from_bytes(raw[..32].try_into()?);
        let pq = ml_dsa_65::PrivateKey::try_from_bytes(raw[32..32 + PQ_SK].try_into()?).map_err(|e| anyhow!(e))?;
        let pq_pub = ml_dsa_65::PublicKey::try_from_bytes(raw[32 + PQ_SK..].try_into()?).map_err(|e| anyhow!(e))?;
        Ok(Self { ed, pq, pq_pub })
    }

    pub fn load_or_create(path: &str) -> Result<Self> {
        if std::path::Path::new(path).exists() {
            return Self::load(path);
        }
        let k = Self::generate()?;
        k.save(path)?;
        Ok(k)
    }
}

pub fn address(public: &[u8]) -> String {
    hex::encode(&sha384(&[public])[..20])
}

/// True only if both the Ed25519 and the ML-DSA signature are valid.
pub fn verify(public: &[u8], msg: &[u8], sig: &[u8]) -> bool {
    if public.len() != ED_PUB + PQ_PUB || sig.len() != ED_SIG + PQ_SIG {
        return false;
    }
    let ed_ok = ed25519_dalek::VerifyingKey::from_bytes(public[..ED_PUB].try_into().unwrap())
        .and_then(|k| k.verify(msg, &ed25519_dalek::Signature::from_bytes(sig[..ED_SIG].try_into().unwrap())))
        .is_ok();
    let pq_ok = ml_dsa_65::PublicKey::try_from_bytes(public[ED_PUB..].try_into().unwrap())
        .map(|k| k.verify(msg, sig[ED_SIG..].try_into().unwrap(), &[]))
        .unwrap_or(false);
    ed_ok && pq_ok
}
