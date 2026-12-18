# OSEI plan and math

Each number is marked:

- **(D)** derived: worked out by calculation
- **(M)** measured on an RTX 3050 laptop GPU (6 GB) with `osei bench`
- **(A)** assumed: a best guess that V0 cannot measure yet

## 1. Goal

Build a model from scratch that:

1. grows its own parameters,
2. learns from many workers,
3. does not forget what it knew,
4. pays only for checked work.

## 2. Model

- Type: decoder transformer with a mixture of experts
- Vocabulary: 16,000 tokens, own tokenizer
- Width 768, 8 layers
- 4 layers use one shared network. 4 layers use experts.
- Each token uses the best 2 experts.

Sizes **(D, M)**. The built model matches the calculation:

- Shared core: 50.10M
- One expert: 10.04M
- Total with 4 experts: 90.26M
- Used per token: 70.19M

Growth law **(D)**:

```
total = 50.1M + N x 10.04M + router
```

- 1,000 experts = 10.1B parameters
- 10,000 experts = 100.4B parameters

## 3. Memory on a 6 GB GPU

- A trainable parameter costs 16 bytes. A frozen one costs 2 bytes. **(D)**
- Training all 4 experts at batch 8 x 512 tokens peaks at about 4.0 GB. It fits. **(M)**
- Mixed precision uses bfloat16. It needs no loss scaling, so there is less state to audit.
- Training every expert stops fitting at about 15 to 20 experts. **(D)**

**Design rule:** experts live in groups of 4 to 8. A worker trains the core plus one group. Memory per worker then stays the same however big the model gets.

## 4. Routing

- A flat router costs more than the experts once there are about 6,500 experts. **(D)**
- So routing has two levels: pick a group, then pick 2 experts in it.

## 5. Training time on one laptop

- Cost: 4.2e8 operations per token. **(D)**
- Speed: about 8,800 tokens per second. **(M)**
- Data needed: 1.8B tokens (20 per parameter). **(A)**
- Time: about 2.4 days. **(D)**
- One GPU cannot run workers in parallel. Local workers take turns and only prove the protocol.
- Training saves its state every few minutes so it can resume.

## 6. Cost of a frontier model

- 100B parameters and 2 trillion tokens need 1.2e24 operations. **(D)**
- At the measured speed that is about 10,300 years on one RTX 3050. **(D, M)**
- 100,000 such GPUs would need about 38 days at perfect efficiency. **(D)**

## 7. Bandwidth

- A worker uploads only what it trained: 70 to 90 MB per round. **(D)**
- Workers sync once every 500 steps.
- This is 2,000 times less data than syncing every step. **(D)**
- On a 10 Mbps link **(A)** an upload takes 56 seconds. A round of 500 steps takes about 233 seconds at the measured speed **(D)**, so that is 24% extra unless the upload overlaps with training.
- Updates are stored as int8, 4 times smaller than full precision. **(M)**

## 8. Audits and stake

- Each round is split into intervals.
- With chance `p`, a validator re-runs one random interval. It must match exactly.
- `C` = cost of honest work, `R` = reward, `S` = stake.

Honest work wins for any amount of cheating when **(D)**:

```
S > C / p - R
```

Examples with C = 0.8 R:

- Audit every round: no stake needed
- Audit 1 round in 10: stake above 7 R
- Audit 1 round in 20: stake above 15 R

Audit cost is small: 5% of training when every round is audited across 20 intervals. **(D)**

This holds only if:

- the re-run gives the exact same bits, and
- the audited interval is picked after the worker commits.

Measured: the same training run gives the same SHA-384 hash twice, on CPU and on the GPU (full model, 100 steps). **(M)**
This needs libtorch's deterministic mode. Without it the full model did not repeat. The program refuses to start if it cannot turn that mode on.
In tests, a faked interval is caught whenever it is audited, and a swapped update is always caught. **(M)**
Not yet shown: the same bits on two different GPU models. That is V2 work.

## 9. Validators

If one third of validators are dishonest and `m` are picked at random, the chance that all are dishonest is **(D)**:

- m = 5: 0.41%
- m = 10: 0.0017%
- m = 20: about 3 in 10 billion

The committee of 10 starts in V2. V0 has a single validator on the same computer, so it trusts that validator.

Other limits **(D)**:

- The ledger needs at least 3f + 1 validators to survive f bad ones.
- Krum merging needs at least 2f + 3 workers to survive f bad ones.

## 10. Rewards

```
score  = verified_work x quality x uniqueness x compliance
payout = pool x score / sum_of_scores
```

Rules that tests must prove:

- No payout is negative.
- Payouts add up to the pool exactly.
- Failed work earns zero.
- If every score is zero, the pool carries over.
- Splitting into many accounts earns nothing extra. **(D)**

Known weak point: one worker gains when others score lower. Attacks on this are tested in V2.

Supply: the reward halves on a fixed schedule, so total supply has a hard cap. **(D)**

## 11. Growth and forgetting

- A new expert starts as a slightly changed copy of the busiest one and is switched off. The model's output is exactly the same before and after it is added. **(M)**
- During a trial, a quarter of the training tokens use the model as it would be with the new expert switched on. The rest use the model as it is. So the trial trains exactly what the test will measure.
- The new expert's own weights use the full learning rate, even when the rest of the model has slowed down.
- It keeps learning even when the normal update is refused, because training a switched-off expert cannot change the model's answers.
- From round 4 of the trial it is tested every round: the same model with and without it, on held-back text. It is kept the first time it helps, and removed after 16 rounds if it never does.
- Each of these tests uses a stricter bar (1 in 20,000), so the chance of ever keeping a useless expert stays below 1 in 1,000. **(D)**
- When an update is refused because it made things worse, the next rounds use half the learning rate. When it is refused because it helped too little to be sure, the learning rate doubles back.
- An update is accepted only if it improves held-out loss with 99.9% confidence.
- An update is rolled back if any saved test set gets worse. In V0 the saved test sets come from the same text as the training data, so forgetting after a change of data is not tested yet.
- A new expert is added when loss stops improving, the router is saturated, and the budget allows it.

## 12. Cryptography

- **Signatures:** ML-DSA-65 with Ed25519. Both must be valid. Built and tested.
- **Hashing:** SHA-384. Built.
- **Root keys:** SLH-DSA. Planned for V5.
- **Key exchange:** ML-KEM-768 with X25519. Planned for V1, when machines first talk to each other.
- One signature covers a whole update. Overhead is 0.005% of the upload. **(D)**
- Combining many post-quantum signatures into one is not mature yet. Votes are checked one by one.

## 13. Security

- **Fake accounts:** stake is required to take part.
- **Poisoned updates:** robust merging, loss checks, saved test sets and rollback. This limits damage. It does not remove it. Robust merging needs 3 or more workers; with 2 it is a plain average.
- **Fake work:** audits and stake (section 8).
- **Replayed work:** every task has a one-time number inside the signature.
- **Supply chain:** pinned dependencies and safe weight files only.
- **Internet data:** handled in a sandbox. It can never change weights, the ledger or keys directly.

## 14. The app, the chat and the agent

- GitHub holds only source code and releases. Model weights, training data and rewards never pass through it.
- The app is one program and one page: a **Start mining** button, the wallet, and a chat.
- **Stop** saves state so mining can resume.
- The page listens on this computer only. It refuses requests that do not come from its own page.
- In V0 the button runs the whole loop on one laptop. Finding peers and moving weights between miners arrives in V1.

Chat:

- A reply is produced one token at a time. Keys and values of earlier tokens are stored, so each new token costs one position of work, not the whole text again.
- Text is sent to the page as it is produced. The model is loaded once and stays in memory.
- The same prompt with the same settings and seed always gives the same reply, so replies are cached.
- Every reply has a receipt: model hash, hash of the prompt, hash of the reply, settings and seed, signed with the wallet key (Ed25519 + ML-DSA-65). `osei receipt FILE` checks one.
- A receipt proves who signed a reply and which model they name. It does not yet prove the model really produced it. That needs a re-run by someone else, which is planned for V4.

Agent (`osei agent`):

- One prompt for chatting and for running the node: mine, verify, wallet, status, notes.
- Commands are found by exact name, by unique prefix (a prefix tree), or by word search over their descriptions (BM25 over an inverted index).
- A command found by word search is never run without asking first.
- The model does not choose commands. It is far too small for that.

## 15. Phases

**V0 Engine (in progress).** Miner app with a Start mining button, tokenizer, model, growth, pruning, replay, tests, toy ledger, signed updates, local audit.
Done when: the model grows from 4 to 8 experts with no loss of old skills, and all rules above pass. The rules pass. The growth has not happened yet.

**V1 Mining.** Real workers over a peer-to-peer network.
Done when: 3 or more machines match single-machine results and survive a worker dropping out.

**V2 Proof.** Audits across different GPUs, stake, penalties, attack tests.
Done when: every scripted attack loses money.

**V3 Learning.** Approved data sources with licence and duplicate filters. Automatic growth.
Done when: one month of nonstop training passes every saved test.

**V4 Inference.** The network serves the model.
Done when: answers match a single-machine reference.

**V5 Chain.** Own blockchain, post-quantum keys, outside audit.

**V6 Public.** Launch after security, economic and legal review.

Self-directed research by the model starts as a sandboxed test in V3. It can suggest tasks. It can never merge its own results.

## 16. Open risks

- A small core with many experts may not match one large model.
- Exact re-runs across different GPUs are hard to build.
- Reward gaming and poisoning are reduced, not solved.

## 17. What V0 does today

All code is C++17. GPU maths runs on libtorch. Signatures and hashing use OpenSSL 3.5.

The engine was first written in Python, then in Rust, then in C++. Each version was checked against the one before:

- The C++ and Rust versions give the same training hash, bit for bit, on the CPU and on the GPU.
- Each can verify, and continue, a network folder made by the other.
- Hashes, Merkle proofs, payout splits and an ML-DSA-65 signature made by Python all match.

Built and tested (`make check`):

- the tokenizer (byte-level BPE) and the model, from scratch
- repeatable training with checkpoints and resume
- signed commitments, random audits and penalties
- merging updates, with rollback when tests get worse
- trial experts: add, train, test, keep or remove
- the ledger and exact payouts, in whole numbers only
- the page with Start, Stop and a streamed chat
- signed reply receipts
- the agent command line

Not built yet:

- the network between machines (V1). Today all workers run on one computer and take turns.
- the same bits across different GPU models (V2)
- growth by whole groups inside the miner. The model supports it and it is tested, but the miner only grows expert by expert so far.
- chat over the network. Today the chat runs on your own computer only.
- outside data sources, inference serving by other nodes, the real blockchain (V3 to V5)

## 18. What the growth experiments showed

Growth has not been shown to help yet. This is what was actually run.

- **Run 1** (Python prototype). All 7 trial experts were removed, but a bug meant they were never trained before being tested.
- **Run 2** (same prototype, after fixes). Stopped before any trial began.
- **Run 3** (Rust, small model, 27 rounds). The trial started while the model was still improving. Its gain stayed slightly negative. The learning rate then sank to its floor and most rounds were refused.
- **Run 4** (C++, 0.77M-parameter model, 40 rounds). With the fixes from run 3: trial tokens route as if the new expert were on, its router row starts as a copy, the plateau window is 6 rounds, and the learning rate can rise again.
  - Loss fell from 8.34 to 2.42 in 18 rounds, then stalled.
  - Growth started by itself at round 20, after only two refused rounds. Rounds 16 and 17 had still improved the loss by about 0.01 each, and the learning rate was still swinging between 1/8 and 1/32. So this was a stall, not a proven plateau: the trigger is still too eager.
  - All trial rounds but one were refused, so the trial ran inside the stall.
  - The trial expert was trained for 16 rounds. Its measured gain stayed between −0.0027 and −0.0003. It was removed.

What these runs established:

- The trigger, the trial, the audit of trial rounds, the test and the removal all work.
- A trained trial expert gets a full test, and is removed when it does not help.

Run 4 is inconclusive: the trial ran during a stall, not a plateau.

- **Run 5** (same model and settings, 62 rounds). Growth now waits until at most one round in the window was accepted.
  - The trigger held off while the model was still learning slowly, and started the first trial at round 22.
  - Trial 1: gain +0.0005 after 16 rounds. Removed.
  - Trial 2, started at the true plateau (loss 2.4568, no accepted round since round 33): gain rose from −0.0011 to +0.0020 by its last round. Removed.
- **Run 6** (continues run 5, 40 more rounds). The trial test now reads 8 times more held-back text, so a small real gain can stand out from noise.
  - Trial 3: gain +0.0006 after 16 rounds. Removed.
  - Trial 4: −0.0007 at round 8 when the run ended. No result.
  - No round was accepted in all 40 rounds. The loss stayed at 2.4568.

What runs 5 and 6 show:

- The growth trigger and the trial test now work as designed.
- At a real plateau, trained trial experts end with small positive gains, from +0.0005 to +0.0020. None came near the bar to be kept.
- On a model this small (0.77M parameters), a copied expert adds very little. This does not yet say whether growth helps a larger model.

Still owed before V0 is done: an accepted expert. Next: repeat on the `small` model (5M parameters) with more text per round.

## 19. Known issues

- **Stalled rounds.** In run 4, 16 of the last 20 rounds were refused, and the learning rate moved between 1/8 and 1/64 without settling. A refused round pays nothing at the time. Its pool carries over and is paid in one lump at the next merge (750 coins at round 32), to whoever did that round's work.
- **Plateaus stop the pay.** Once the model stalls, nearly every round is refused (all 40 in run 6). Miners are paid only when a later round is accepted.
- V0 has one validator, on the same computer. Everything it signs is trusted.
- A reply receipt proves who signed a reply and which model they name, not that the model produced it.
- The MetaMask link is stored on this computer only. It is not on any chain.
- Linux on x86-64 only. Turning on libtorch's deterministic mode depends on it.
- The build takes libtorch from a pip-installed PyTorch 2.6.
