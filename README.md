# OSEI

**Open-Source Self-Evolving Intelligence**

An AI model that anyone can help train, that grows over time, and that pays people for useful GPU work.

> **Status: V0 in progress.** The model, mining, audits, rewards, chat and agent work on one computer and are tested. Two things are still open: growth has not yet been shown to help, and the network between computers is not built.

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

## The app

GitHub holds only the source code. Training never goes through GitHub.

You start the app and open one page. It has a **Start mining** button, your wallet, and a chat with the model.

![The OSEI page](assets/app.png)

- **Mine.** Press the button. The miner trains on your GPU, signs its result, gets audited, and shows the test coins it earned. Press **Stop** at any time. Your progress is saved.
- **Chat.** Write the start of a text and the model continues it. Words appear as they are produced. You can chat while mining.
- **Signed replies.** Every reply comes with a receipt: which model it names, with which settings, signed by your wallet key. Anyone can check that you signed it.
- **MetaMask.** Press **Connect MetaMask** and sign one short message. It links your MetaMask address to your OSEI wallet. No transaction is sent and no money moves.

Today everything runs on your own computer, and the page only answers to your own browser. Reaching other miners over the internet comes in V1.

The model is small and trained on short stories. It continues text. It does not answer questions yet.

## The agent

One prompt in the terminal, for chatting and for running your node.

```
$ osei agent
osei> /mine 2; /verify
  round 16: loss 2.4000 -> 2.3588  merged  paid 50.0000 coins
  round 17: loss 2.3588 -> 2.3247  merged  paid 50.0000 coins
  Ledger and model are consistent. Minted 1100.0000, burned 0.0000.
osei> how many coins do I have
Run /wallet? [y/N] y
  miner 0  59a7145668081a8a3f92b022139c593202995296  513.8781 coins
  miner 1  31894736c150650c2f0d94c840420911a0113238  386.1219 coins
  total 900.0000 test coins (no money value), stake 200.0000
osei> Once upon a time
, there was a little girl named Amy. Amy had a toy box...
```

- A line that starts with `/` is a command. A short prefix is enough: `/ver` runs `/verify`.
- A plain line goes to the model, unless it clearly names a command. Then the agent asks before running it.
- Steps can be chained with `;`. Notes can be saved and found again with `/remember` and `/recall`.

The model does not choose the commands. It is far too small for that. Commands are matched by name and by word search.

## Try it

OSEI is written in C++. For GPU maths it uses libtorch, the engine behind PyTorch.

You need:

- Linux on x86-64
- A C++17 compiler, CMake and Ninja
- OpenSSL 3.5 or newer (for the post-quantum signatures)
- The nlohmann-json headers
- PyTorch 2.6 installed with pip, which brings libtorch with it. A GPU is optional.

```
make build
./build/osei init      # downloads a small text sample and sets up a local network
./build/osei app       # opens the page at http://127.0.0.1:8757
```

Other commands:

```
./build/osei mine --rounds 5              # mine from the terminal
./build/osei chat "Once upon a time"      # one reply in the terminal
./build/osei agent                        # chat and run the node from one prompt
./build/osei verify                       # replay the ledger and check the model
./build/osei bench                        # measure speed of the full model
make check                                # run all tests
```

## Measured on an RTX 3050 laptop (6 GB)

- Full model: 90.26M parameters
- Training speed: about 8,800 tokens per second
- Peak GPU memory: about 4.0 GB
- Same training run twice gives the same hash, bit for bit (100 steps, full model)
- Chat with the small demo model (5M parameters): about 200 tokens per second, first word at once
- Tokenizer: learns a 4,096-token vocabulary from 20 MB of text in about 1 second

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

- This will not match GPT or Claude on one laptop. A model that size needs about 10,000 years of training on one such GPU. Only a large network can do that.
- Open training of large models already exists (Templar, Covenant). What is new here is the growing model and the nonstop learning.
- Nobody has shown that a small core with thousands of experts can match one big model. That is the question this project tests.
- Growth has not been shown to help yet. The steps all work: add an expert, train it, test it, keep or remove it. In the latest runs, trial experts started at a real plateau and ended with small gains (+0.0005 to +0.0020), too small to pass the test. That was on a very small model (0.77M parameters). No expert has been accepted so far. See the [plan](docs/PLAN.md), sections 18 and 19.
- Coins are test coins. They have no money value. Linking MetaMask does not put them on a blockchain.

## Read more

- [Full plan and math](docs/PLAN.md)

## Built on

- [DiLoCo](https://arxiv.org/abs/2311.08105): training over slow internet links
- [Templar / Gauntlet](https://arxiv.org/abs/2505.21684): rewards for open training
- [Gensyn Verde](https://arxiv.org/abs/2502.19405): checking work from untrusted machines
- [Sparse Upcycling](https://arxiv.org/abs/2212.05055): growing expert models
- NIST FIPS 203, 204, 205: post-quantum cryptography

## License

[Apache License 2.0](LICENSE). You may use, change and share the code, also in products, as long as you keep the license and the [notice](NOTICE). It also grants the patent rights needed to use the code.

The libraries and the sample text that OSEI uses keep their own licenses. See [THIRD_PARTY.md](THIRD_PARTY.md).
