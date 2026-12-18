# OSEI

**Open-Source Self-Evolving Intelligence**

An AI model that anyone can help train, that grows over time, and that pays people for useful GPU work.

> **Status: V0 in progress.** The model, mining loop, audits, rewards and miner page work on one computer and are tested. Two things are still open: no new expert has passed the acceptance test yet, and the network between computers is not built.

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

![The miner page](assets/miner.png)

When you press the button, the miner trains on your GPU, signs its result, gets audited, and shows the test coins it earned.

Press **Stop** at any time. Your progress is saved.

Today the miner runs on one computer. Finding other miners over the internet comes in V1.

## Try it

OSEI is written in Rust. For GPU maths it uses libtorch, the engine behind PyTorch.

You need:

- Linux on x86-64
- Rust (stable)
- PyTorch 2.6 installed with pip, which brings libtorch with it. A GPU is optional.

```
cargo build --release
./target/release/osei init      # downloads a small text sample and sets up a local network
./target/release/osei app       # opens the miner page at http://127.0.0.1:8757
```

Other commands:

```
./target/release/osei mine --rounds 5   # mine from the terminal
./target/release/osei verify            # replay the ledger and check the model
./target/release/osei bench             # measure speed of the full model
cargo test --release                    # run all 37 tests
```

## Measured on an RTX 3050 laptop (6 GB)

- Full model: 90.26M parameters
- Speed: about 8,100 tokens per second
- Peak GPU memory: about 4.0 GB
- Same training run twice gives the same hash, bit for bit (100 steps, full model)

## Why cheating does not pay

A validator re-checks a random part of the work. If it does not match, the worker loses their stake.

Honest work wins whenever:

```
stake > cost / audit_rate - reward
```

With a re-check on every round, honest work wins even with no stake at all.

## Security

- **Post-quantum signatures:** ML-DSA (NIST FIPS 204), paired with Ed25519
- **Hashing:** SHA-384
- **Planned:** ML-KEM key exchange (FIPS 203) for the network, SLH-DSA root keys (FIPS 205) for the chain
- **Bad updates:** rejected by tests, and rolled back if they slip through

## Roadmap

![Roadmap](assets/roadmap.svg)

- **V0 Engine (in progress).** A growing model that runs on one laptop.
- **V1 Mining.** Many machines train together over the internet.
- **V2 Proof.** Cheating is detected and punished.
- **V3 Learning.** The model keeps learning from approved data.
- **V4 Inference.** Anyone can use the model through the network.
- **V5 Chain.** The coin moves to its own blockchain.
- **V6 Public.** Launch, only after security and legal review.

## Honest limits

- This will not match GPT or Claude on one laptop. A model that size needs about 11,000 years of training on one such GPU. Only a large network can do that.
- Open training of large models already exists (Templar, Covenant). What is new here is the growing model and the nonstop learning.
- Nobody has shown that a small core with thousands of experts can match one big model. That is the question this project tests.
- Growth has not had a fair test yet. The steps all work: add an expert, train it, test it, keep or remove it. But no expert has been accepted so far, and no run has reached a natural plateau with a trained trial expert. See the [plan](docs/PLAN.md), sections 18 and 19.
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
