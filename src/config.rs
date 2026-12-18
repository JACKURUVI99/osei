//! Model sizes.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ModelConfig {
    pub vocab: i64,
    pub d: i64,
    pub layers: i64,
    pub heads: i64,
    pub dense_hidden: i64,
    pub expert_hidden: i64,
    pub moe_layers: Vec<i64>,
    /// Experts in a new group.
    pub group_size: usize,
    /// A group never grows past this.
    pub max_group_size: usize,
    pub top_k: i64,
    pub ctx: i64,
}

impl ModelConfig {
    /// The V0 model: a 50M core plus 4 experts of 10M.
    pub fn full() -> Self {
        Self { vocab: 16000, d: 768, layers: 8, heads: 12, dense_hidden: 3072, expert_hidden: 1632,
               moe_layers: vec![1, 3, 5, 7], group_size: 4, max_group_size: 8, top_k: 2, ctx: 512 }
    }
    /// A quick model for short demos on a GPU.
    pub fn small() -> Self {
        Self { vocab: 4096, d: 256, layers: 4, heads: 4, dense_hidden: 1024, expert_hidden: 512,
               moe_layers: vec![1, 3], ctx: 256, ..Self::full() }
    }
    /// A toy model for tests on a CPU.
    pub fn tiny() -> Self {
        Self { vocab: 512, d: 64, layers: 4, heads: 4, dense_hidden: 128, expert_hidden: 64,
               moe_layers: vec![1, 3], ctx: 64, ..Self::full() }
    }
    pub fn preset(name: &str) -> Option<Self> {
        match name {
            "full" => Some(Self::full()),
            "small" => Some(Self::small()),
            "tiny" => Some(Self::tiny()),
            _ => None,
        }
    }
}
