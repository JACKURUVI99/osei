# OSEI

**Open-Source Self-Evolving Intelligence**

An AI model that anyone can help train, that grows over time, and that pays people for useful GPU work.

> **Status: design stage.** No code yet. This repo holds the plan and the math behind it.

![How OSEI works](assets/overview.svg)

## The idea

- **Open.** No single company owns the model.
- **Growing.** The model adds new parts when it needs more capacity.
- **Always learning.** Training never stops.
- **Fair.** You earn coins only for work that is checked and found useful.

## The model

One shared core, plus many small expert networks. Each token uses the core and only 2 experts, so the model can get bigger without getting slower.

![The model](assets/model.svg)

- Shared core: 50M parameters
- Each expert: 10M parameters
- First version: 4 experts, 90M parameters in total
- New experts are added only when tests show they help

## Mining

Mining here means training. There is no wasted hashing.

![The mining loop](assets/loop.svg)

1. **Train** a small piece of the model on your GPU.
2. **Commit** by signing your result.
3. **Audit.** A validator re-runs a random part of your work.
4. **Merge.** Your update joins the model if it passes the tests.
5. **Reward.** You get test coins.

## One button

GitHub holds only the source code. Training never goes through GitHub.

You install the miner, press **Start mining**, and it does the rest by itself.

![The miner app](assets/miner.svg)

*The numbers in the picture are examples.*

When you press the button, the miner:

1. finds other miners on the network,
2. downloads the piece of the model it will train,
3. trains on your GPU,
4. signs and sends its result,
5. shows the coins you earned.

Press **Stop** at any time. Your progress is saved.

## Why cheating does not pay

A validator re-checks a random part of the work. If it does not match, the worker loses their stake.

Honest work wins whenever:

```
stake > cost / audit_rate - reward
```

With a re-check on every round, honest work wins even with no stake at all.

## Security

- **Post-quantum signatures:** ML-DSA (NIST FIPS 204), paired with Ed25519
- **Post-quantum key exchange:** ML-KEM (NIST FIPS 203)
- **Root keys:** SLH-DSA (NIST FIPS 205)
- **Hashing:** SHA-384
- **Bad updates:** rejected by tests, and rolled back if they slip through

## Roadmap

![Roadmap](assets/roadmap.svg)

- **V0 Engine.** A growing model that runs on one laptop.
- **V1 Mining.** Many machines train together over the internet.
- **V2 Proof.** Cheating is detected and punished.
- **V3 Learning.** The model keeps learning from approved data.
- **V4 Inference.** Anyone can use the model through the network.
- **V5 Chain.** The coin moves to its own blockchain.
- **V6 Public.** Launch, only after security and legal review.

## Honest limits

- This will not match GPT or Claude on one laptop. A model that size needs about 12,700 GPU-years of training. Only a large network can do that.
- Open training of large models already exists (Templar, Covenant). What is new here is the growing model and the nonstop learning.
- Nobody has shown that a small core with thousands of experts can match one big model. That is the question this project tests.
- Coins are test coins. They have no money value.

## Read more

- [Full plan and math](docs/PLAN.md)

## Built on

- [DiLoCo](https://arxiv.org/abs/2311.08105): training over slow internet links
- [Templar / Gauntlet](https://arxiv.org/abs/2505.21684): rewards for open training
- [Gensyn Verde](https://arxiv.org/abs/2502.19405): checking work from untrusted machines
- [Sparse Upcycling](https://arxiv.org/abs/2212.05055): growing expert models
- NIST FIPS 203, 204, 205: post-quantum cryptography

## License

Open source. The license will be chosen before the first code release.
