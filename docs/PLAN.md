# OSEI plan and math

Each number is marked:

- **(D)** derived: worked out by calculation
- **(A)** assumed: a best guess
- **(M)** measured later: the first test run will replace it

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

Sizes **(D)**:

- Shared core: 50.12M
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
- Fixed costs: about 2.5 GB for activations, outputs and the GPU runtime. **(D, M)**
- Training all 4 experts needs about 4 GB. It fits. **(D, M)**
- Training every expert stops fitting at about 15 to 20 experts. **(D)**

**Design rule:** experts live in groups of 4 to 8. A worker trains the core plus one group. Memory per worker then stays the same however big the model gets.

## 4. Routing

- A flat router costs more than the experts once there are about 6,500 experts. **(D)**
- So routing has two levels: pick a group, then pick 2 experts in it.

## 5. Training time on one laptop

- Cost: 4.2e8 operations per token. **(D)**
- Speed: 4,700 to 7,100 tokens per second. **(A, M)**
- Data needed: 1.8B tokens. **(A)**
- Time: 3 to 4.5 days. **(D)**
- One GPU cannot run workers in parallel. Local workers take turns and only prove the protocol.
- Training saves its state every few minutes so it can resume.

## 6. Cost of a frontier model

- 100B parameters and 2 trillion tokens need 1.2e24 operations. **(D)**
- That is about 12,700 years on one RTX 3050. **(D)**
- 100,000 such GPUs would need about 46 days at perfect efficiency. **(D)**

## 7. Bandwidth

- A worker uploads only what it trained: 70 to 90 MB per round. **(D)**
- Workers sync once every 500 steps.
- This is 2,000 times less data than syncing every step. **(D)**
- On a 10 Mbps link an upload takes 56 seconds, about 16% of a round. **(D)**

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

## 9. Validators

If one third of validators are dishonest and `m` are picked at random, the chance that all are dishonest is **(D)**:

- m = 5: 0.41%
- m = 10: 0.0017%
- m = 20: about 3 in 10 billion

The first version uses m = 10.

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

- A new expert starts silent. The model's output is the same before and after it is added.
- An update is accepted only if it improves held-out loss with 99.9% confidence.
- An update is rolled back if any saved test set gets worse.
- A new expert is added when loss stops improving, the router is saturated, and the budget allows it.

## 12. Cryptography

- **Signatures:** ML-DSA-65 with Ed25519. Both must be valid.
- **Root keys:** SLH-DSA
- **Key exchange:** ML-KEM-768 with X25519
- **Hashing:** SHA-384
- One signature covers a whole update. Overhead is 0.005% of the upload. **(D)**
- Combining many post-quantum signatures into one is not mature yet. Votes are checked one by one.

## 13. Security

- **Fake accounts:** stake is required to take part.
- **Poisoned updates:** robust merging, loss checks, saved test sets and rollback. This limits damage. It does not remove it.
- **Fake work:** audits and stake (section 8).
- **Replayed work:** every task has a one-time number inside the signature.
- **Supply chain:** pinned dependencies and safe weight files only.
- **Internet data:** handled in a sandbox. It can never change weights, the ledger or keys directly.

## 14. The miner app

- GitHub holds only source code and releases. Model weights, training data and rewards never pass through it.
- The miner is one program with one button: **Start mining**.
- It finds peers, downloads the core and one expert group, trains, signs, uploads, and shows earnings.
- Weights move between miners directly and are checked by their hash.
- **Stop** saves state so mining can resume.
- In V0 the button runs the whole loop on one laptop. The peer-to-peer network arrives in V1.

## 15. Phases

**V0 Engine.** Miner app with a Start mining button, tokenizer, model, growth, pruning, replay, tests, toy ledger, signed updates, local audit.
Done when: the model grows from 4 to 8 experts with no loss of old skills, and all rules above pass.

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

## 17. First step

Build the tokenizer and model, then run a GPU test that replaces every **(A)** and **(M)** with a measured value.
