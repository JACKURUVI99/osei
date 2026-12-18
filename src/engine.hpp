// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// OSEI: the model, training, and the node that mines, audits, merges and pays.
#pragma once
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "base.hpp"

namespace osei {

using Tensor = torch::Tensor;
using Tensors = std::map<std::string, Tensor>;
constexpr auto F = torch::kFloat32;

// Call once at start-up, before any tensor work. Turns on libtorch's deterministic
// mode, so training gives the same bits on every run. Audits depend on it.
void deterministic();
torch::Device best_device();

// ---- tensors on disk ---------------------------------------------------------
Hash hash_tensors(const Tensors& t);   // name, type, shape and every byte count
Tensors read_tensors(const std::string& path);                    // safetensors format
void write_tensors(const Tensors& t, const std::string& path);    // atomic
Tensor tensor_i64(const std::vector<int64_t>& v);
Tensor tensor_f32(const std::vector<float>& v);

// ---- model sizes -------------------------------------------------------------
struct ModelConfig {
    int64_t vocab = 16000, d = 768, layers = 8, heads = 12, dense_hidden = 3072, expert_hidden = 1632;
    std::vector<int64_t> moe_layers = {1, 3, 5, 7};
    size_t group_size = 4;        // experts in a new group
    size_t max_group_size = 8;    // a group never grows past this
    int64_t top_k = 2, ctx = 512;

    static ModelConfig full() { return {}; }     // the V0 model: a 50M core plus 4 experts of 10M
    static ModelConfig small();                  // a quick model for short demos on a GPU
    static ModelConfig micro();                  // so small that it fills up fast: for growth experiments
    static ModelConfig tiny();                   // a toy model for tests on a CPU
    static std::optional<ModelConfig> preset(const std::string& name);
    bool is_moe(int64_t layer) const;
    ojson to_json() const;
    static ModelConfig from_json(const json& j);
};

// Which experts and groups are in use. Saved with the weights.
struct Flags {
    std::vector<std::vector<bool>> enabled, trial;
    std::vector<bool> group_enabled;
};

struct Out {
    Tensor logits;
    Tensor balance;   // pushes the router to spread tokens over the experts
    Tensor load;      // share of tokens whose first choice was each expert
};

struct Count {
    int64_t core, expert;
    size_t experts;
    int64_t total, per_token;
};

struct GenOptions {
    size_t max_new = 120;
    double temperature = 0.8;   // 0 = always the most likely token
    int64_t top_k = 40;         // sample only from the k most likely tokens
    u64 seed = 0;
    int64_t stop = -1;          // stop when this token is produced
};

// Group number a parameter belongs to, or nothing for the shared core.
std::optional<size_t> group_of(const std::string& name);

// The growing model: a shared core plus groups of experts.
//
// Every token uses the core and the best 2 experts of one group. The group is
// picked once per sequence, so a worker only needs the core and one group.
class Model {
  public:
    Model(const ModelConfig& cfg, u64 seed, torch::Device device);   // weights depend only on the seed
    static Model load(const std::string& path, torch::Device device);
    void save(const std::string& path) const;
    Tensors tensors() const;      // weights plus the flags, as named tensors
    Hash hash() const { return hash_tensors(tensors()); }

    const Tensor& p(const std::string& name) const;
    size_t n_groups() const { return flags.group_enabled.size(); }
    std::vector<size_t> sizes() const;
    std::vector<std::string> scope(size_t gid) const;   // the core plus one group: what a task trains
    Count count() const;
    static int64_t count_for(const ModelConfig& cfg, const std::vector<size_t>& sizes);

    // Scores of each group for each sequence. Switched-off groups can be masked out.
    Tensor route(const Tensor& tokens, bool masked) const;
    // Run one group on a batch. `trial_share` and `seed` only matter while training a trial
    // expert: the seed decides which tokens it sees, the same way on every machine.
    Out forward(const Tensor& tokens, size_t gid, double trial_share = 0.0, u64 seed = 0) const;
    // Continue a text. Each new token reuses the stored keys and values of the earlier
    // ones, so a token costs one position of work instead of the whole sequence.
    std::vector<int64_t> generate(const std::vector<int64_t>& prompt, const GenOptions& opt,
                                  const std::function<bool(int64_t)>& on_token = {}) const;

    // Growth. A new expert or group changes nothing until it is accepted.
    size_t add_expert(size_t gid, size_t src, u64 seed);
    void accept_expert(size_t gid, size_t idx);
    void remove_expert(size_t gid, size_t idx);
    size_t add_group(size_t src);
    void accept_group(size_t gid) { flags.group_enabled[gid] = true; }

    ModelConfig cfg;
    Tensors params;
    Flags flags;
    torch::Device device;
    bool half;   // bfloat16 maths on the GPU, full precision weights

  private:
    struct Cache;
    Model(ModelConfig cfg, Tensors params, Flags flags, torch::Device device);
    Tensor h(const Tensor& t) const { return half ? t.to(torch::kBFloat16) : t; }
    Tensor lin(const Tensor& x, const std::string& name) const;
    Tensor norm(const Tensor& x, const std::string& name) const;
    Tensor rope(const Tensor& x, int64_t t, int64_t offset = 0) const;
    Tensor feed(int64_t layer, const Tensor& hf, size_t gid, double trial_share, u64 seed, Tensor* balance, Tensor* load) const;
    Tensor experts(const Tensor& xf, const std::string& g, size_t gid, double trial_share, u64 seed, Tensor* balance, Tensor* load) const;
    Tensor step(int64_t token, size_t gid, Cache& cache) const;
    std::vector<std::string> moe_groups(size_t gid) const;
    Tensor cos_, sin_;
};

// ---- training ----------------------------------------------------------------
// A training round is a pure function of (starting weights, task). That is what
// lets a validator re-run any part of it and compare hashes.
struct Task {
    std::string id;
    u64 round = 0;
    std::string worker;
    size_t gid = 0, shard = 0;
    u64 seed = 0;
    std::string base;              // hash of the model this task starts from
    size_t intervals = 0, steps = 0, batch = 0;   // steps are per interval
    u64 lr_micro = 0;              // learning rate in millionths, so the ledger holds no fractions
    u64 warmup = 0;
    u64 trial_share_milli = 0;     // share of tokens a trial expert sees, in thousandths
    u64 trial_lr_micro = 0;        // learning rate for the trial expert's own weights; 0 = same as the rest
    std::vector<size_t> replay;
    json to_json() const;
    static Task from_json(const json& j);
};

// Trains the core plus one group with a hand-written AdamW.
class Trainer {
  public:
    using OnStep = std::function<void(u64 step, double loss, double tokens_per_sec)>;
    Trainer(const Model& model, Task task, const Corpus& corpus);
    Tensors state() const;          // weights, both AdamW moments and the step: what is hashed and audited
    Hash state_hash() const { return hash_tensors(state()); }
    void save_state(const std::string& path) const;
    void load_state(const std::string& path);
    Tensors weights() const;
    // Run n steps. Returns false if it was asked to stop early.
    bool run(size_t n, const std::function<bool()>& stop = {}, const OnStep& on_step = {});
    u64 step = 0;
    Task task;

  private:
    const Model& model_;
    const Corpus& corpus_;
    std::vector<std::string> names_;
    std::vector<Tensor> params_, m_, v_;
};

// Loss of each sequence. Trial experts are not used.
std::vector<double> seq_losses(const Model& model, const Seqs& seqs, std::optional<size_t> gid = std::nullopt);
double mean(const std::vector<double>& x);
constexpr double Z = 3.09;         // one-sided 99.9% confidence
// A trial expert is tested up to 20 times. Each test uses this stricter bar (1 in 20,000),
// so the chance of ever accepting a useless expert stays below 1 in 1,000.
constexpr double Z_TRIAL = 3.89;
constexpr u64 TRIAL_LOOKS = 20;
// True if `fresh` losses beat `old` by more than `margin`, with the confidence that z stands for.
bool improves(const std::vector<double>& old, const std::vector<double>& fresh, double margin = 0.0, double z = Z);
// True if `fresh` is worse than `old` by more than `tolerance`, with 99.9% confidence.
bool regresses(const std::vector<double>& old, const std::vector<double>& fresh, double tolerance);

json bench(const std::string& preset, size_t steps, size_t batch);

// ---- node ----------------------------------------------------------------------
// Network rules. Whole numbers only, because they are written to the ledger.
struct Params {
    u64 emission = 50 * UNIT;       // units paid per round at the start
    u64 halving = 210'000;          // the reward halves every this many rounds
    u64 stake = 100 * UNIT;
    size_t intervals = 4, steps = 10, batch = 8;
    u64 lr_micro = 300;             // learning rate in millionths
    u64 warmup = 20;
    u64 outer_lr_milli = 700, outer_mu_milli = 900;
    size_t gate_m = 64;             // sequences in each test set
    int64_t tolerance_micro = 20'000;   // how much worse a saved test set may get, in millionths of a nat
    u64 duplicate_cos_milli = 980;
    size_t max_experts = 8;
    u64 trial_rounds = 4;           // a trial expert is first tested after this many rounds
    u64 trial_share_milli = 250;
    size_t plateau_window = 6;
    u64 plateau_gain_milli = 10;
    uint32_t max_lr_shift = 6;      // the learning rate can be halved at most this many times
    u64 trial_cooldown = 8;         // after a trial expert is removed, wait this many rounds
    u64 trial_max_rounds = 16;      // a trial expert is removed after this many rounds
    uint32_t lr_recover_after = 4;  // after this many merged rounds in a row, the learning rate doubles back one step
    json to_json() const;
    static Params from_json(const json& j);
};

// The learning-rate shift after a refused round. A step that made things worse was too big: halve.
// A step that helped, but by too little to be sure, was too small: double back.
inline size_t shift_after_refusal(size_t shift, bool too_big, size_t max_shift) {
    if (too_big) return std::min(shift + 1, max_shift);
    return shift > 0 ? shift - 1 : 0;
}

constexpr size_t TRIAL_TEXT = 8;     // the trial test reads this many times more held-back text than the merge test

struct Trial {
    size_t gid = 0, idx = 0;
    size_t src = 0;                 // the expert it was copied from
    u64 age = 0;                    // rounds it has been trained for
    int64_t last_gain_micro = 0;    // loss gain at its last test, in millionths of a nat
};

struct Net {
    ModelConfig config;
    u64 round = 0, version = 0;
    size_t workers = 0;
    std::optional<Trial> trial;
    std::vector<double> history;    // loss on the gate set after each round
    Params params;
    uint32_t lr_shift = 0;          // how many times the learning rate has been halved
    bool last_merged = true;
    u64 next_trial_round = 0;       // no new trial starts before this round
    uint32_t merged_streak = 0;
    json to_json() const;
    static Net from_json(const json& j);
};

// A worker's signed promise: the Merkle root of its states and the hash of its update.
struct Commit {
    json body;
    std::string public_key, sig;    // hex
    json to_json() const { return {{"body", body}, {"public", public_key}, {"sig", sig}}; }
};

struct WorkerReport {
    bool ok = false;
    std::string reason;
    double quality = 0;
    bool unique = true;
};

struct RoundResult {
    u64 round = 0;
    bool merged = false;
    double loss_before = 0, loss_after = 0;
    std::map<std::string, WorkerReport> workers;
    std::map<std::string, u64> paid;   // units paid to each worker
    json to_json() const;
};

// The change in each tensor, stored as int8 plus one scale per row. About 4x smaller than
// full precision. Each row has its own scale, so a row that moves a lot does not blur the others.
Tensors quantize(const Tensors& fin, const Tensors& base);
Tensor dequantize(const Tensors& delta, const std::string& name);
std::vector<std::string> delta_names(const Tensors& delta);
// Plain mean for 1-2 workers. With 3 or more, the highest and lowest value of every weight are dropped.
Tensor robust_mean(const std::vector<Tensor>& parts);

class Node {
  public:
    // Lets tests plant a dishonest worker.
    using Cheat = std::function<void(Node&, size_t worker, const Task&, Commit&, const Keys&)>;
    struct Audit {
        bool ok;
        std::string reason;
        size_t index;
    };

    Node(std::string home, torch::Device device);
    void reload();                  // read again what another process changed on disk
    std::string p(const std::string& rel) const { return home + "/" + rel; }
    std::string model_path(u64 version) const { return p("model/v" + std::to_string(version) + ".safetensors"); }
    Keys keys(const std::string& name) const { return Keys::load_or_create(p("keys/" + name + ".key")); }
    bool lock();                    // only one miner may work on a folder
    void unlock();

    void init(const ModelConfig& cfg, size_t workers, u64 seed, const Params& params);
    const Corpus& corpus() const;
    Model load_model() const;
    std::string base_hash() const;  // hash of the model every task in this round starts from
    void status(const json& update) const;
    json summary() const;

    // Worker: train one task, saving a state at every interval boundary so any interval
    // can be audited. Returns nothing if asked to stop. Safe to call again: it resumes.
    std::optional<Commit> work(const Task& task, const Keys& keys);
    // What a worker hands over for interval boundary i: the state file and its proof.
    std::pair<std::string, Proof> prove(const Task& task, size_t i) const;

    // Validator: re-run one random interval and compare bits.
    static size_t audit_index(const Commit& commit, View nonce, size_t intervals);
    Audit audit(const Task& task, const Commit& commit, View nonce) const;
    Task make_task(size_t worker, const std::string& address) const;
    // Train, audit, score, merge and pay. Returns nothing if asked to stop.
    std::optional<RoundResult> run_round(const Cheat& cheat = {});

    bool want_growth(const Model& model, const Corpus& corpus) const;
    size_t start_trial(Model& model, const Corpus& corpus);
    State verify() const;           // replay the ledger and check the model file is the one it names

    std::string home;
    torch::Device device;
    std::optional<Net> net;
    Ledger ledger;
    std::shared_ptr<std::atomic<bool>> stop = std::make_shared<std::atomic<bool>>(false);

  private:
    const Net& the_net() const;
    void save_net() const { write_json(p("net.json"), net->to_json()); }
    std::string round_dir(const Task& t) const { return p("rounds/" + std::to_string(t.round) + "/" + t.worker); }
    void audit_inner(const Task& task, const Commit& commit, size_t index) const;
    Tensors outer() const;
    void save_outer(const Tensors& momentum) const;
    void clean(u64 round) const;
    std::vector<double> load_of(const Model& model, const Corpus& corpus, size_t gid) const;
    void structure_changed(const Model& model, const std::string& why, const json& extra);
    void grow(Model& model, const Corpus& corpus);
    mutable std::shared_ptr<Corpus> corpus_;
    double speed_ = 0;
    int lock_fd_ = -1;
};

}  // namespace osei
