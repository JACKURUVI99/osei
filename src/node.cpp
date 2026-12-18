// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// One node: it gives out tasks, trains them, audits them, merges the good ones and pays.
// In V0 the validator and all workers run on one computer and take turns.
#include <algorithm>
#include <chrono>
#include <cmath>

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include "engine.hpp"

namespace osei {
namespace {

const std::string SCALE = "#scale";

bool ends_with(const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

std::vector<std::string> list_dir(const std::string& path) {
    std::vector<std::string> out;
    if (DIR* d = opendir(path.c_str())) {
        while (dirent* e = readdir(d)) {
            std::string name = e->d_name;
            if (name != "." && name != "..") out.push_back(name);
        }
        closedir(d);
    }
    return out;
}

std::vector<Hash> leaves_of(const std::vector<std::string>& hashes) {
    std::vector<Hash> out;
    for (const auto& h : hashes) out.push_back(hash_from_hex(h));
    return out;
}

std::vector<std::string> read_hashes(const std::string& path) {
    auto j = read_json(path);
    return j && j->is_array() ? j->get<std::vector<std::string>>() : std::vector<std::string>{};
}

Tensors copy_to_cpu(const Tensors& t) {
    Tensors out;
    for (const auto& [n, w] : t) out[n] = w.to(torch::kCPU).clone();
    return out;
}

void set_weights(const Model& model, const Tensors& weights) {
    torch::NoGradGuard no_grad;
    for (const auto& [n, w] : weights) Tensor(model.p(n)).copy_(w.to(model.device));
}

double scalar(const Tensor& t) { return t.item<double>(); }

}  // namespace

// ---- records -------------------------------------------------------------------
json Params::to_json() const {
    return {{"emission", emission}, {"halving", halving}, {"stake", stake}, {"intervals", intervals}, {"steps", steps},
            {"batch", batch}, {"lr_micro", lr_micro}, {"warmup", warmup}, {"outer_lr_milli", outer_lr_milli},
            {"outer_mu_milli", outer_mu_milli}, {"gate_m", gate_m}, {"tolerance_micro", tolerance_micro},
            {"duplicate_cos_milli", duplicate_cos_milli}, {"max_experts", max_experts}, {"trial_rounds", trial_rounds},
            {"trial_share_milli", trial_share_milli}, {"plateau_window", plateau_window},
            {"plateau_gain_milli", plateau_gain_milli}, {"max_lr_shift", max_lr_shift}, {"trial_cooldown", trial_cooldown},
            {"trial_max_rounds", trial_max_rounds}, {"lr_recover_after", lr_recover_after}};
}

Params Params::from_json(const json& j) {
    Params p;
    p.emission = j.at("emission"), p.halving = j.at("halving"), p.stake = j.at("stake");
    p.intervals = j.at("intervals"), p.steps = j.at("steps"), p.batch = j.at("batch");
    p.lr_micro = j.at("lr_micro"), p.warmup = j.at("warmup");
    p.outer_lr_milli = j.at("outer_lr_milli"), p.outer_mu_milli = j.at("outer_mu_milli");
    p.gate_m = j.at("gate_m"), p.tolerance_micro = j.at("tolerance_micro"), p.duplicate_cos_milli = j.at("duplicate_cos_milli");
    p.max_experts = j.at("max_experts"), p.trial_rounds = j.at("trial_rounds"), p.trial_share_milli = j.at("trial_share_milli");
    p.plateau_window = j.at("plateau_window"), p.plateau_gain_milli = j.at("plateau_gain_milli"), p.max_lr_shift = j.at("max_lr_shift");
    p.trial_cooldown = j.value("trial_cooldown", p.trial_cooldown);
    p.trial_max_rounds = j.value("trial_max_rounds", p.trial_max_rounds);
    p.lr_recover_after = j.value("lr_recover_after", p.lr_recover_after);
    if (p.intervals < 1 || p.steps < 1 || p.batch < 1 || p.gate_m < 2 || p.max_lr_shift > 32) fail("bad network settings");
    return p;
}

json Net::to_json() const {
    json t = nullptr;
    if (trial) t = {{"gid", trial->gid}, {"idx", trial->idx}, {"src", trial->src}, {"age", trial->age}, {"last_gain_micro", trial->last_gain_micro}};
    return {{"config", config.to_json()}, {"round", round}, {"version", version}, {"workers", workers}, {"trial", t},
            {"history", history}, {"params", params.to_json()}, {"lr_shift", lr_shift}, {"last_merged", last_merged},
            {"next_trial_round", next_trial_round}, {"merged_streak", merged_streak}};
}

Net Net::from_json(const json& j) {
    Net n;
    n.config = ModelConfig::from_json(j.at("config"));
    n.round = j.at("round"), n.version = j.at("version"), n.workers = j.at("workers");
    if (j.contains("trial") && j["trial"].is_object()) {
        const json& t = j["trial"];
        n.trial = Trial{t.at("gid"), t.at("idx"), t.value("src", size_t(0)), t.value("age", u64(0)), t.value("last_gain_micro", int64_t(0))};
    }
    n.history = j.at("history").get<std::vector<double>>();
    n.params = Params::from_json(j.at("params"));
    n.lr_shift = j.at("lr_shift"), n.last_merged = j.at("last_merged");
    n.next_trial_round = j.value("next_trial_round", u64(0));
    n.merged_streak = j.value("merged_streak", uint32_t(0));
    return n;
}

json RoundResult::to_json() const {
    json w = json::object();
    for (const auto& [a, r] : workers) w[a] = {{"ok", r.ok}, {"reason", r.reason}, {"quality", r.quality}, {"unique", r.unique}};
    return {{"round", round}, {"merged", merged}, {"loss_before", loss_before}, {"loss_after", loss_after}, {"workers", w}, {"paid", paid}};
}

// ---- updates -------------------------------------------------------------------
Tensors quantize(const Tensors& fin, const Tensors& base) {
    Tensors out;
    for (const auto& [n, f] : fin) {
        Tensor d = f.to(torch::kCPU) - base.at(n).to(torch::kCPU);
        Tensor s;
        if (d.dim() >= 2) {
            std::vector<int64_t> rest;
            for (int64_t i = 1; i < d.dim(); i++) rest.push_back(i);
            s = d.abs().amax(rest, true) / 127.0;
        } else {
            s = (d.abs().max() / 127.0).reshape({1});
        }
        out[n] = (d / s.clamp_min(1e-30)).round().clamp(-127.0, 127.0).to(torch::kInt8);
        out[n + SCALE] = s;
    }
    return out;
}

Tensor dequantize(const Tensors& delta, const std::string& n) { return delta.at(n).to(F) * delta.at(n + SCALE); }

std::vector<std::string> delta_names(const Tensors& delta) {
    std::vector<std::string> out;
    for (const auto& kv : delta) {
        if (!ends_with(kv.first, SCALE)) out.push_back(kv.first);
    }
    return out;
}

Tensor robust_mean(const std::vector<Tensor>& parts) {
    Tensor x = torch::stack(parts, 0);
    if (parts.size() < 3) return x.mean(std::vector<int64_t>{0}, false, F);
    return std::get<0>(x.sort(0, false)).narrow(0, 1, int64_t(parts.size()) - 2).mean(std::vector<int64_t>{0}, false, F);
}

// An update only counts if it has the shapes and types the model expects.
static void check_delta(const Tensors& delta, const Tensors& base) {
    for (const auto& n : delta_names(delta)) {
        auto b = base.find(n);
        auto s = delta.find(n + SCALE);
        if (b == base.end() || s == delta.end() || delta.at(n).scalar_type() != torch::kInt8 || delta.at(n).sizes() != b->second.sizes() ||
            s->second.scalar_type() != F || !s->second.isfinite().all().item<bool>()) {
            fail("update does not fit the model");
        }
    }
}

// ---- set-up --------------------------------------------------------------------
Node::Node(std::string home_, torch::Device device_) : home(std::move(home_)), device(device_), ledger(home + "/ledger.jsonl") {
    if (auto j = read_json(p("net.json"))) net = Net::from_json(*j);
}

void Node::reload() {
    ledger.refresh();
    if (auto j = read_json(p("net.json"))) net = Net::from_json(*j);
}

const Net& Node::the_net() const {
    if (!net) fail("network is not set up. Run: osei init");
    return *net;
}

bool Node::lock() {
    if (lock_fd_ >= 0) return true;
    lock_fd_ = open(p("lock").c_str(), O_WRONLY | O_CREAT, 0644);
    if (lock_fd_ >= 0 && flock(lock_fd_, LOCK_EX | LOCK_NB) == 0) return true;
    if (lock_fd_ >= 0) close(lock_fd_);
    lock_fd_ = -1;
    return false;
}

void Node::unlock() {
    if (lock_fd_ >= 0) close(lock_fd_);
    lock_fd_ = -1;
}

void Node::init(const ModelConfig& cfg, size_t workers, u64 seed, const Params& params) {
    if (net) fail("this folder already holds a network");
    for (const char* d : {"keys", "model", "rounds"}) make_dirs(p(d));
    chmod(p("keys").c_str(), 0700);
    Model model(cfg, seed, torch::kCPU);
    Net n;
    n.config = cfg, n.workers = workers, n.params = params;
    net = n;
    model.save(model_path(0));
    Keys val = keys("validator");
    ledger.append("genesis", {{"params", params.to_json()}, {"config", cfg.to_json()}, {"model", hex(model.hash())}}, val);
    for (size_t w = 0; w < workers; w++) {
        Keys k = keys("miner-" + std::to_string(w));
        ledger.append("register", {{"address", k.address()}, {"public", hex(k.public_key())}, {"stake", params.stake}}, val);
    }
    save_net();
}

const Corpus& Node::corpus() const {
    if (!corpus_) corpus_ = std::make_shared<Corpus>(p("data/tokens.bin"), size_t(the_net().config.ctx));
    return *corpus_;
}

Model Node::load_model() const { return Model::load(model_path(the_net().version), device); }

std::string Node::base_hash() const {
    if (const Entry* e = ledger.last("model")) return e->body.value("hash", "");
    if (ledger.entries.empty()) fail("the ledger is empty");
    return ledger.entries[0].body.value("model", "");
}

// ---- status --------------------------------------------------------------------
void Node::status(const json& update) const {
    json st = read_json(p("status.json")).value_or(json::object());
    if (!st.is_object()) st = json::object();
    st.update(update);
    try {
        write_json(p("status.json"), st);
    } catch (const Error&) {
    }
}

json Node::summary() const {
    if (!net) return {{"ready", false}};
    State st = ledger.state();
    u64 coins = 0, stake = 0;
    for (size_t w = 0; w < net->workers; w++) {
        std::string a = keys("miner-" + std::to_string(w)).address();
        coins += st.balances.count(a) ? st.balances[a] : 0;
        stake += st.stakes.count(a) ? st.stakes[a] : 0;
    }
    std::vector<size_t> sizes = {net->config.group_size};
    if (const Entry* e = ledger.last("model")) sizes = e->body.at("sizes").get<std::vector<size_t>>();
    size_t experts = 0;
    for (size_t s : sizes) experts += s;
    json trial = nullptr;
    if (net->trial) trial = {{"age", net->trial->age}, {"last_gain_micro", net->trial->last_gain_micro}};
    return {{"ready", true}, {"round", net->round}, {"version", net->version}, {"experts", experts},
            {"params", Model::count_for(net->config, sizes)}, {"coins", double(coins) / double(UNIT)},
            {"stake", double(stake) / double(UNIT)}, {"loss", net->history.empty() ? json(nullptr) : json(net->history.back())},
            {"trial", trial}, {"model", base_hash()}, {"live", read_json(p("status.json")).value_or(json::object())}};
}

// ---- worker --------------------------------------------------------------------
std::optional<Commit> Node::work(const Task& task, const Keys& k) {
    std::string d = round_dir(task);
    make_dirs(d);
    write_json(d + "/task.json", task.to_json());
    Model model = load_model();
    Trainer tr(model, task, corpus());
    Tensors base = copy_to_cpu(tr.weights());
    std::vector<std::string> hashes = read_hashes(d + "/hashes.json");
    if (hashes.empty()) {
        tr.save_state(d + "/state_0.safetensors");
        hashes.push_back(hex(tr.state_hash()));
        write_json(d + "/hashes.json", hashes);
    } else {
        tr.load_state(d + "/state_" + std::to_string(hashes.size() - 1) + ".safetensors");
    }
    size_t total = task.intervals * task.steps;
    auto last_note = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    auto on_step = [&](u64 step, double loss, double tps) {
        speed_ = speed_ == 0 ? tps : 0.9 * speed_ + 0.1 * tps;
        auto now = std::chrono::steady_clock::now();
        if (now - last_note < std::chrono::milliseconds(250) && step != total) return;   // a few notes a second are enough
        last_note = now;
        status({{"state", "mining"}, {"round", task.round}, {"step", step}, {"steps", total}, {"loss", std::round(loss * 1e4) / 1e4},
                {"tokens_per_sec", std::round(speed_)}, {"gpu", device.is_cuda()}});
    };
    while (hashes.size() <= task.intervals) {
        if (!tr.run(task.steps, [&] { return stop->load(); }, on_step)) return std::nullopt;
        tr.save_state(d + "/state_" + std::to_string(hashes.size()) + ".safetensors");
        hashes.push_back(hex(tr.state_hash()));
        write_json(d + "/hashes.json", hashes);
    }
    Tensors delta = quantize(tr.weights(), base);
    write_tensors(delta, d + "/delta.safetensors");
    Commit c;
    c.body = {{"task", task.id}, {"worker", k.address()}, {"base", task.base}, {"root", hex(merkle_root(leaves_of(hashes)))},
              {"delta", hex(hash_tensors(delta))}, {"intervals", task.intervals}, {"steps", task.steps},
              {"tokens", total * task.batch * size_t(the_net().config.ctx)}};
    c.sig = hex(k.sign(canon(c.body)));
    c.public_key = hex(k.public_key());
    write_json(d + "/commit.json", c.to_json());
    return c;
}

std::pair<std::string, Proof> Node::prove(const Task& task, size_t i) const {
    std::string d = round_dir(task);
    std::vector<std::string> hashes = read_hashes(d + "/hashes.json");
    if (hashes.empty()) fail("no hashes");
    if (i >= hashes.size()) fail("no such interval");
    return {d + "/state_" + std::to_string(i) + ".safetensors", merkle_proof(leaves_of(hashes), i)};
}

// ---- validator -----------------------------------------------------------------
// Which interval a nonce selects. The nonce is chosen after the commitment, so a worker cannot know it in advance.
size_t Node::audit_index(const Commit& commit, View nonce, size_t intervals) {
    Bytes root;
    try {
        root = unhex(commit.body.value("root", ""));
    } catch (const std::exception&) {
    }
    Hash h = sha384({root, nonce});
    return size_t(read_be64(h.data() + 40) % intervals);
}

Node::Audit Node::audit(const Task& task, const Commit& commit, View nonce) const {
    size_t index = audit_index(commit, nonce, task.intervals);
    try {
        audit_inner(task, commit, index);
        return {true, "ok", index};
    } catch (const std::exception& e) {
        return {false, e.what(), index};
    }
}

void Node::audit_inner(const Task& task, const Commit& commit, size_t index) const {
    const json& b = commit.body;
    Bytes pub = unhex(commit.public_key);
    if (!osei::verify(pub, canon(b), unhex(commit.sig))) fail("bad signature");
    size_t n = task.intervals;
    json want = {{"worker", task.worker}, {"task", task.id}, {"base", task.base}, {"intervals", n}, {"steps", task.steps},
                 {"tokens", n * task.steps * task.batch * size_t(the_net().config.ctx)}};
    if (!b.is_object() || address(pub) != task.worker) fail("commitment does not match the task");
    for (const auto& [key, value] : want.items()) {
        if (!b.contains(key) || b[key] != value) fail("commitment does not match the task");
    }
    if (!b.contains("root") || !b["root"].is_string() || !b.contains("delta") || !b["delta"].is_string()) fail("commitment does not match the task");
    Hash root = hash_from_hex(b["root"].get<std::string>());
    Model model = load_model();
    Trainer tr(model, task, corpus());
    Tensors base = copy_to_cpu(tr.weights());
    // 1. The run must start from the agreed model with an empty optimizer.
    if (!merkle_verify(root, 0, tr.state_hash(), prove(task, 0).second)) fail("did not start from the agreed model");
    // 2. Re-run the chosen interval.
    auto load = [&](size_t i, const std::string& what) {
        auto [path, proof] = prove(task, i);
        try {
            tr.load_state(path);
        } catch (const std::exception&) {
            fail(what + " is unreadable");
        }
        if (tr.step != i * task.steps || !merkle_verify(root, i, tr.state_hash(), proof)) fail(what + " is not the committed one");
    };
    load(index, "state " + std::to_string(index));
    tr.run(task.steps);
    if (!merkle_verify(root, index + 1, tr.state_hash(), prove(task, index + 1).second)) {
        fail("interval " + std::to_string(index) + " does not reproduce");
    }
    // 3. The update that gets merged must be the end of the committed run.
    load(n, "final state");
    Tensors delta = read_tensors(round_dir(task) + "/delta.safetensors");
    std::string claimed = b["delta"].get<std::string>();
    if (hex(hash_tensors(delta)) != claimed || hex(hash_tensors(quantize(tr.weights(), base))) != claimed) {
        fail("update does not match the trained weights");
    }
}

Task Node::make_task(size_t w, const std::string& addr) const {
    const Net& n = the_net();
    const Params& pr = n.params;
    u64 r = n.round, m = n.workers, shards = corpus().n_shards;
    std::vector<size_t> seen;                       // shards used in earlier rounds, for replay
    for (u64 q = 0; q < r && seen.size() < shards; q++) {
        for (u64 x = 0; x < m; x++) seen.push_back(size_t((q * m + x) % shards));
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    }
    if (seen.size() > 8) seen.erase(seen.begin(), seen.end() - 8);
    Hash h = sha384({unhex(ledger.head()), be64(r), be64(w)});
    Task t;
    t.id = "r" + std::to_string(r) + "-w" + std::to_string(w);
    t.round = r, t.worker = addr, t.gid = 0, t.shard = size_t((r * m + w) % shards), t.seed = read_be64(h.data());
    t.base = base_hash(), t.intervals = pr.intervals, t.steps = pr.steps, t.batch = pr.batch;
    t.lr_micro = std::max<u64>(pr.lr_micro >> n.lr_shift, 1);
    t.warmup = std::min<u64>(pr.warmup, std::max<u64>(u64(pr.intervals * pr.steps) / 4, 1));
    t.trial_share_milli = n.trial ? pr.trial_share_milli : 0;
    t.trial_lr_micro = n.trial ? pr.lr_micro : 0;
    t.replay = seen;
    return t;
}

std::optional<RoundResult> Node::run_round(const Cheat& cheat) {
    deterministic();
    the_net();
    Keys val = keys("validator");
    // If a crash hit after a round was paid but before it was noted here, trust the ledger.
    net->round = ledger.state().next_round;
    if (const Entry* e = ledger.last("model")) {
        u64 v = e->body.value("version", net->version);
        if (exists(model_path(v))) net->version = v;
    }
    const Params pr = net->params;
    const u64 r = net->round;
    const Corpus& data = corpus();
    std::map<std::string, Commit> commits;
    std::map<std::string, Task> tasks;
    for (size_t w = 0; w < net->workers; w++) {
        Keys k = keys("miner-" + std::to_string(w));
        std::string dir = p("rounds/" + std::to_string(r) + "/" + k.address());
        std::optional<Task> saved;
        if (auto j = read_json(dir + "/task.json")) {
            try {
                saved = Task::from_json(*j);
            } catch (const json::exception&) {
            }
        }
        // A saved task from before a crash is only good if the model has not moved on since.
        if (saved && saved->base != base_hash()) {
            remove_all(dir);
            saved.reset();
        }
        Task task;
        if (saved) {
            task = *saved;
        } else {
            task = make_task(w, k.address());
            ledger.append("task", task.to_json(), val);
        }
        std::optional<Commit> commit = work(task, k);
        if (!commit) {
            status({{"state", "stopped"}});
            return std::nullopt;
        }
        if (cheat) cheat(*this, w, task, *commit, k);
        tasks[k.address()] = task;
        commits[k.address()] = *commit;
    }
    for (const auto& kv : commits) {
        const Commit& c = kv.second;
        bool done = std::any_of(ledger.entries.begin(), ledger.entries.end(), [&](const Entry& e) {
            return e.kind == "commit" && e.body.is_object() && e.body.value("body", json::object()).value("task", json()) == c.body.value("task", json());
        });
        if (!done) ledger.append("commit", c.to_json(), val);
    }

    status({{"state", "checking"}});
    Model model = load_model();
    Seqs gate = data.gate_set(pr.gate_m);
    std::vector<Seqs> suites = data.suites(pr.gate_m);
    std::vector<double> base_gate = seq_losses(model, gate);
    std::vector<std::vector<double>> base_suites;
    for (const Seqs& s : suites) base_suites.push_back(seq_losses(model, s));
    Tensors base_w;
    for (const auto& [n, t] : model.params) base_w[n] = t.detach().clone();
    std::map<std::string, u128> scores;
    std::map<std::string, Tensors> good, passed;     // good: improves the model and is not a copy. passed: audited.
    RoundResult result;
    for (const auto& [addr, c] : commits) {
        const Task& task = tasks[addr];
        Bytes nonce = random_bytes(32);              // chosen only after the commitment is on the ledger
        Audit a = audit(task, c, nonce);
        ledger.append("audit", {{"task", task.id}, {"nonce", hex(nonce)}, {"interval", a.index}, {"ok", a.ok}, {"reason", a.reason}}, val);
        double quality = 0;
        bool unique = true, ok = a.ok;
        std::string reason = a.reason;
        if (ok) {
            try {
                Tensors delta = read_tensors(round_dir(task) + "/delta.safetensors");
                check_delta(delta, base_w);
                std::vector<std::string> names = delta_names(delta);
                Tensors cand, restore;
                for (const auto& n : names) {
                    cand[n] = base_w[n] + dequantize(delta, n).to(device);
                    restore[n] = base_w[n];
                }
                set_weights(model, cand);
                quality = std::max(mean(base_gate) - mean(seq_losses(model, gate)), 0.0);
                set_weights(model, restore);
                if (!std::isfinite(quality)) quality = 0;
                for (const auto& kv : good) {        // a copy of someone else's update earns nothing
                    const Tensors& other = kv.second;
                    double dot = 0, na = 0, nb = 0;
                    for (const auto& n : names) {
                        if (!other.count(n)) continue;
                        Tensor x = dequantize(delta, n), y = dequantize(other, n);
                        dot += scalar((x * y).sum(torch::kFloat64));
                        na += scalar((x * x).sum(torch::kFloat64));
                        nb += scalar((y * y).sum(torch::kFloat64));
                    }
                    if (na == 0 || nb == 0 || dot / (std::sqrt(na) * std::sqrt(nb)) > double(pr.duplicate_cos_milli) / 1000.0) unique = false;
                }
                if (quality > 0 && unique) good[addr] = delta;
                passed[addr] = delta;
            } catch (const std::exception& e) {
                ok = false;
                reason = e.what();
                set_weights(model, base_w);
            }
        }
        if (!ok) ledger.append("slash", {{"address", addr}, {"amount", pr.stake}, {"task", task.id}}, val);
        // score = verified work x quality x uniqueness x compliance, all whole numbers
        u128 tokens = c.body.value("tokens", u64(0));
        scores[addr] = ok && unique ? tokens * u128(quality * 1e6) : 0;
        result.workers[addr] = {ok, reason, quality, unique};
    }

    bool merged = false;
    bool too_big = good.empty();     // set when the step made things worse, not just too little better
    double new_loss = mean(base_gate);
    if (!good.empty()) {
        std::vector<std::string> names;
        for (const auto& kv : good) {
            for (const auto& n : delta_names(kv.second)) names.push_back(n);
        }
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        Tensors avg, restore;
        for (const auto& n : names) {
            std::vector<Tensor> parts;
            for (const auto& kv : good) {
                if (kv.second.count(n)) parts.push_back(dequantize(kv.second, n));
            }
            avg[n] = robust_mean(parts).to(device);
            restore[n] = base_w[n];
        }
        Tensors mom = outer();
        // First try a step with momentum, then a plain average.
        const double tries[2][2] = {{double(pr.outer_lr_milli) / 1000.0, double(pr.outer_mu_milli) / 1000.0}, {1.0, 0.0}};
        for (const auto& [lr, mu] : tries) {
            Tensors new_mom, cand;
            for (const auto& n : names) {
                Tensor stepv = avg[n];
                if (mu > 0) {
                    auto it = mom.find(n);
                    Tensor old = it != mom.end() && it->second.sizes() == avg[n].sizes() ? it->second.to(device) : torch::zeros_like(avg[n]);
                    new_mom[n] = old * mu + avg[n];
                    stepv = avg[n] + new_mom[n] * mu;
                }
                cand[n] = base_w[n] + stepv * lr;
            }
            set_weights(model, cand);
            std::vector<double> cand_gate = seq_losses(model, gate);
            double tol = double(pr.tolerance_micro) / 1e6;
            bool worse = false;
            for (size_t i = 0; i < suites.size() && !worse; i++) worse = regresses(base_suites[i], seq_losses(model, suites[i]), tol);
            if (improves(base_gate, cand_gate) && !worse) {
                merged = true;
                new_loss = mean(cand_gate);
                save_outer(new_mom);
                break;
            }
            too_big = worse || mean(cand_gate) >= mean(base_gate);
            set_weights(model, restore);
        }
        if (!merged) save_outer({});      // a refused step means the old momentum points the wrong way
    }
    // A trial expert is switched off, so training it cannot change the model's answers.
    // Its weights are therefore updated from every audited worker, even when the merge is refused.
    std::optional<Trial> trial = net->trial;
    bool trained_trial = trial && !passed.empty();
    if (trained_trial) {
        torch::NoGradGuard no_grad;
        int64_t row = int64_t(trial->idx);
        for (const auto& [n, param] : model.params) {
            if (group_of(n) != std::optional<size_t>(trial->gid)) continue;
            std::vector<Tensor> parts;
            for (const auto& kv : passed) {
                if (kv.second.count(n)) parts.push_back(dequantize(kv.second, n).select(0, row));
            }
            if (parts.empty()) continue;
            Tensor fresh = base_w[n].select(0, row) + robust_mean(parts).to(device);
            Tensor(param).narrow(0, row, 1).copy_(fresh.unsqueeze(0));
        }
    }
    if (merged || trained_trial) {
        net->version += 1;
        model.save(model_path(net->version));
        std::vector<std::string> from;
        for (const auto& kv : good) from.push_back(kv.first);
        ledger.append("model", {{"round", r}, {"version", net->version}, {"why", merged ? "merge" : "trial expert trained"},
                                {"sizes", model.sizes()}, {"hash", hex(model.hash())}, {"workers", from}}, val);
    }
    u64 pool = emission(r, pr.emission, pr.halving) + ledger.state().carry;
    std::map<std::string, u64> amounts;
    if (merged) {
        amounts = split_pool(pool, scores);
    } else {
        for (const auto& kv : scores) amounts[kv.first] = 0;
    }
    json score_text = json::object();
    for (const auto& [a, s] : scores) score_text[a] = u128_str(s);
    ledger.append("payout", {{"round", r}, {"amounts", amounts}, {"scores", score_text}}, val);

    net->history.push_back(new_loss);     // every round counts, so a stall shows up as a plateau
    net->last_merged = merged;
    if (merged) {
        // Steady progress: try the larger step again.
        net->merged_streak += 1;
        if (net->merged_streak >= pr.lr_recover_after && net->lr_shift > 0) {
            net->lr_shift -= 1;
            net->merged_streak = 0;
        }
    } else {
        net->lr_shift = shift_after_refusal(net->lr_shift, too_big, pr.max_lr_shift);
        net->merged_streak = 0;
    }
    net->round += 1;
    save_net();
    grow(model, data);
    clean(r);
    result.round = r, result.merged = merged, result.loss_before = mean(base_gate), result.loss_after = new_loss, result.paid = amounts;
    status({{"state", "idle"}, {"last", result.to_json()}});
    return result;
}

Tensors Node::outer() const { return exists(p("model/outer.safetensors")) ? read_tensors(p("model/outer.safetensors")) : Tensors{}; }

void Node::save_outer(const Tensors& momentum) const {
    std::string path = p("model/outer.safetensors");
    if (momentum.empty()) {
        unlink(path.c_str());
        return;
    }
    Tensors all = outer();
    for (const auto& [n, t] : momentum) all[n] = t.to(torch::kCPU);
    write_tensors(all, path);
}

// Audited states are large. Keep the small records, drop the rest.
void Node::clean(u64 r) const {
    std::string round = p("rounds/" + std::to_string(r));
    for (const auto& w : list_dir(round)) {
        for (const auto& f : list_dir(round + "/" + w)) {
            if (ends_with(f, ".safetensors")) unlink((round + "/" + w + "/" + f).c_str());
        }
    }
    u64 v = net->version;
    std::vector<std::string> keep = {"v" + std::to_string(v) + ".safetensors", "v" + std::to_string(v ? v - 1 : 0) + ".safetensors", "outer.safetensors"};
    for (const auto& f : list_dir(p("model"))) {
        if (std::find(keep.begin(), keep.end(), f) == keep.end()) unlink(p("model/" + f).c_str());
    }
}

// ---- growth --------------------------------------------------------------------
// Share of tokens each expert of a group handles, measured on a few held-back sequences.
std::vector<double> Node::load_of(const Model& model, const Corpus& data, size_t gid) const {
    torch::NoGradGuard no_grad;
    Seqs s = data.gate_set(8);
    int64_t m = int64_t(s.first), width = int64_t(s.second.size()) / m;
    Tensor tokens = tensor_i64(s.second).view({m, width}).to(model.device).narrow(1, 0, width - 1);
    Tensor load = model.forward(tokens, gid).load.to(torch::kFloat64).to(torch::kCPU);
    return std::vector<double>(load.data_ptr<double>(), load.data_ptr<double>() + load.numel());
}

// Grow only when progress has stalled over a window long enough for the learning rate to have
// been tried both smaller and larger, and no expert is idle.
bool Node::want_growth(const Model& model, const Corpus& data) const {
    const Net& n = the_net();
    const Params& pr = n.params;
    const std::vector<double>& h = n.history;
    size_t w = pr.plateau_window, total = 0;
    for (size_t s : model.sizes()) total += s;
    if (n.trial || n.round < n.next_trial_round || total >= pr.max_experts || model.sizes()[0] >= model.cfg.max_group_size || h.size() <= w) return false;
    double before = h[h.size() - 1 - w];
    // A plateau needs two things: little gain over the window, and almost no accepted rounds in it.
    // A refused round leaves the loss exactly as it was, so every drop in the history is an accepted round.
    // Small gains that keep coming mean the model is still learning, only slowly: that is not a plateau.
    size_t merges = 0;
    for (size_t i = h.size() - w; i < h.size(); i++) merges += h[i] < h[i - 1];
    bool plateau = before - h.back() < double(pr.plateau_gain_milli) / 1000.0 * before && merges <= 1;
    std::vector<double> load = load_of(model, data, 0);
    double least = INFINITY;
    size_t on = 0;
    for (size_t i = 0; i < load.size(); i++) {
        if (!model.flags.enabled[0][i]) continue;
        least = std::min(least, load[i]);
        on += 1;
    }
    bool busy = least >= 0.5 / double(on);     // no expert is idle, so there is no spare room to use first
    return plateau && busy;
}

void Node::structure_changed(const Model& model, const std::string& why, const json& extra) {
    net->version += 1;
    model.save(model_path(net->version));
    save_outer({});      // momentum no longer fits the new shapes
    json body = {{"round", net->round}, {"version", net->version}, {"why", why}, {"sizes", model.sizes()}, {"hash", hex(model.hash())}};
    body.update(extra);
    ledger.append("model", body, keys("validator"));
    save_net();
}

// Add one trial expert: a copy of the busiest one. The model's answers do not change when it is added.
size_t Node::start_trial(Model& model, const Corpus& data) {
    std::vector<double> load = load_of(model, data, 0);
    size_t src = 0;
    double most = -1;
    for (size_t i = 0; i < load.size(); i++) {
        if (model.flags.enabled[0][i] && load[i] >= most) most = load[i], src = i;
    }
    Bytes head = unhex(ledger.head());
    size_t idx = model.add_expert(0, src, read_be64(head.data()));
    net->trial = Trial{0, idx, src, 0, 0};
    structure_changed(model, "trial expert added", {{"expert", idx}});
    return idx;
}

void Node::grow(Model& model, const Corpus& data) {
    const Params pr = net->params;
    if (!net->trial) {
        if (want_growth(model, data)) start_trial(model, data);
        return;
    }
    Trial trial = *net->trial;
    trial.age += 1;
    if (trial.age < pr.trial_rounds) {
        net->trial = trial;
        save_net();
        return;
    }
    // Test: the same model with and without the new expert, on held-back data.
    // A new expert's gain is small, so this test reads up to 8 times more text than the merge test.
    // The noise in the measured gain shrinks with the square root of the text read.
    size_t m = pr.gate_m * TRIAL_TEXT;
    std::vector<Seqs> sets = {data.gate_set(m)};
    for (const Seqs& s : data.suites(m)) sets.push_back(s);
    std::vector<std::vector<double>> before, after;
    for (const Seqs& s : sets) before.push_back(seq_losses(model, s));
    model.accept_expert(trial.gid, trial.idx);
    for (const Seqs& s : sets) after.push_back(seq_losses(model, s));
    double tol = double(pr.tolerance_micro) / 1e6;
    bool keep = improves(before[0], after[0], 0.0, Z_TRIAL);
    for (size_t i = 1; i < sets.size() && keep; i++) keep = !regresses(before[i], after[i], tol);
    trial.last_gain_micro = int64_t(std::llround((mean(before[0]) - mean(after[0])) * 1e6));
    bool last_look = trial.age >= std::min(pr.trial_max_rounds, pr.trial_rounds + TRIAL_LOOKS - 1);
    if (!keep && !last_look) {
        // Not good enough yet. Switch it off again and keep training it.
        model.flags.enabled[trial.gid][trial.idx] = false;
        model.flags.trial[trial.gid][trial.idx] = true;
        net->trial = trial;
        save_net();
        return;
    }
    // How far the new expert has moved away from the one it was copied from.
    const Tensor& w1 = model.p("blocks." + std::to_string(model.cfg.moe_layers[0]) + ".moe.groups." + std::to_string(trial.gid) + ".w1");
    Tensor own = w1.select(0, int64_t(trial.idx)).detach(), src = w1.select(0, int64_t(trial.src)).detach();
    int64_t apart = int64_t(std::llround(scalar((own - src).norm()) / std::max(scalar(src.norm()), 1e-12) * 1e6));
    if (!keep) model.remove_expert(trial.gid, trial.idx);
    net->trial.reset();
    if (keep) net->history.push_back(mean(after[0]));
    else net->next_trial_round = net->round + pr.trial_cooldown;
    structure_changed(model, keep ? "trial expert accepted" : "trial expert removed",
                      {{"expert", trial.idx}, {"gain_micro", trial.last_gain_micro}, {"rounds", trial.age}, {"apart_micro", apart}});
}

// ---- checks --------------------------------------------------------------------
State Node::verify() const {
    State st = ledger.state();
    if (hex(Model::load(model_path(the_net().version), torch::kCPU).hash()) != base_hash()) fail("model file does not match the ledger");
    return st;
}

}  // namespace osei
