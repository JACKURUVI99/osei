// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// Every rule in docs/PLAN.md that can be tested, tested. Runs on a CPU.
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <set>
#include <sstream>

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>

#include "agent.hpp"
#include "chat.hpp"
#include "ds.hpp"
#include "engine.hpp"
#include "http.hpp"
#include "tokenizer.hpp"

using namespace osei;

// ---- a very small test framework -------------------------------------------------
struct TestCase {
    const char* name;
    void (*fn)();
};
static std::vector<TestCase>& all_tests() {
    static std::vector<TestCase> t;
    return t;
}
struct Register {
    Register(const char* name, void (*fn)()) { all_tests().push_back({name, fn}); }
};
#define TEST(name)                         \
    static void name();                    \
    static Register register_##name(#name, name); \
    static void name()
#define EXPECT(cond)                                                                                           \
    do {                                                                                                      \
        if (!(cond)) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " #cond); \
    } while (0)
#define EXPECT_ERROR(expr)                                                                                          \
    do {                                                                                                            \
        bool threw = false;                                                                                         \
        try {                                                                                                       \
            expr;                                                                                                   \
        } catch (const std::exception&) {                                                                           \
            threw = true;                                                                                           \
        }                                                                                                           \
        if (!threw) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": no error: " #expr); \
    } while (0)

// ---- helpers ---------------------------------------------------------------------
static std::string tmp() {
    static int n = 0;
    std::string d = "/tmp/osei-test-" + std::to_string(getpid()) + "-" + std::to_string(n++);
    make_dirs(d);
    return d;
}

static void copy_dir(const std::string& from, const std::string& to) {
    make_dirs(to);
    DIR* d = opendir(from.c_str());
    if (!d) return;
    while (dirent* e = readdir(d)) {
        std::string name = e->d_name;
        if (name == "." || name == "..") continue;
        struct stat st;
        stat((from + "/" + name).c_str(), &st);
        if (S_ISDIR(st.st_mode)) copy_dir(from + "/" + name, to + "/" + name);
        else write_file(to + "/" + name, read_file(from + "/" + name), int(st.st_mode & 0777));
    }
    closedir(d);
}

static Params test_params() {
    Params p;
    p.intervals = 3, p.steps = 6, p.batch = 8, p.lr_micro = 3000, p.warmup = 5, p.gate_m = 48;
    return p;
}

// A fresh copy of a toy network: tiny model, 2 workers, made-up data.
static Node node() {
    deterministic();
    static std::string base;
    if (base.empty()) {
        base = "/tmp/osei-test-" + std::to_string(getpid()) + "-base";
        make_dirs(base + "/data");
        synthetic(base + "/data/tokens.bin", 512, 120000, 0);
        Node(base, torch::kCPU).init(ModelConfig::tiny(), 2, 0, test_params());
    }
    std::string d = tmp();
    copy_dir(base, d);
    return Node(d, torch::kCPU);
}

static Tensor toy_tokens(int64_t n, int64_t t) {
    Rng rng(3);
    std::vector<int64_t> v(size_t(n * t));
    for (auto& x : v) x = int64_t(rng.below(512));
    return tensor_i64(v).view({n, t});
}

static double max_diff(const Tensor& a, const Tensor& b) { return (a - b).abs().max().item<double>(); }

static Tensor logits(const Model& m, const Tensor& x, size_t gid) {
    torch::NoGradGuard no_grad;
    return m.forward(x, gid).logits;
}

static void resign(Commit& c, const Keys& k) { c.sig = hex(k.sign(canon(c.body))); }

static std::vector<size_t> sz(std::initializer_list<size_t> v) { return v; }

static Bytes join(View a, View b) {
    Bytes out(a.p, a.p + a.n);
    out.insert(out.end(), b.p, b.p + b.n);
    return out;
}

// ---- model size ------------------------------------------------------------------
TEST(full_model_matches_the_plan) {
    Count c = Model(ModelConfig::full(), 0, torch::kCPU).count();
    EXPECT(c.core == 50103552 && c.expert == 10039680 && c.total == 90262272 && c.per_token == 70182912);
    EXPECT(Model::count_for(ModelConfig::full(), {4}) == c.total);
}

TEST(same_seed_gives_the_same_model) {
    Model a(ModelConfig::tiny(), 7, torch::kCPU), b(ModelConfig::tiny(), 7, torch::kCPU);
    EXPECT(a.hash() == b.hash());
    EXPECT(a.hash() != Model(ModelConfig::tiny(), 8, torch::kCPU).hash());
}

// ---- growth ----------------------------------------------------------------------
TEST(new_expert_changes_nothing_when_added) {
    Model m(ModelConfig::tiny(), 1, torch::kCPU);
    Tensor x = toy_tokens(6, 24), before = logits(m, x, 0);
    EXPECT(m.add_expert(0, 2, 5) == 4);
    EXPECT(max_diff(logits(m, x, 0), before) == 0.0);
}

TEST(trial_expert_gets_tokens_and_learns_but_stays_unused) {
    Model m(ModelConfig::tiny(), 1, torch::kCPU);
    Tensor x = toy_tokens(6, 24), before = logits(m, x, 0);
    int64_t idx = int64_t(m.add_expert(0, 2, 5));
    Out out = m.forward(x, 0, 0.5, 11);
    auto grads = torch::autograd::grad({out.logits.sum()}, {m.p("blocks.1.moe.groups.0.w2"), m.p("blocks.1.moe.groups.0.router")});
    for (const Tensor& g : grads) EXPECT(g.select(0, idx).abs().sum().item<double>() > 0.0);
    EXPECT(max_diff(logits(m, x, 0), before) == 0.0);
}

TEST(accept_then_remove_keeps_the_file_loadable) {
    Model m(ModelConfig::tiny(), 1, torch::kCPU);
    Tensor x = toy_tokens(6, 24), before = logits(m, x, 0);
    size_t idx = m.add_expert(0, 2, 5);
    m.accept_expert(0, idx);
    std::string path = tmp() + "/m.safetensors";
    m.save(path);
    Model m2 = Model::load(path, torch::kCPU);
    EXPECT(m2.sizes() == sz({5}));
    EXPECT(m2.hash() == m.hash());
    EXPECT(max_diff(logits(m2, x, 0), logits(m, x, 0)) == 0.0);
    m2.remove_expert(0, idx);
    m2.save(path);
    EXPECT(max_diff(logits(Model::load(path, torch::kCPU), x, 0), before) == 0.0);
}

TEST(new_group_changes_nothing_when_added) {
    Model m(ModelConfig::tiny(), 1, torch::kCPU);
    Tensor x = toy_tokens(6, 24), before = logits(m, x, 0);
    size_t g = m.add_group(0);
    EXPECT(max_diff(logits(m, x, 0), before) == 0.0);
    EXPECT(max_diff(logits(m, x, g), before) == 0.0);              // a copy gives the same answers
    EXPECT(m.route(x, true).argmax(-1).eq(0).all().item<bool>());  // the new group is not used yet
    for (const auto& n : m.scope(g)) EXPECT(n.find("groups.0.") == std::string::npos);
}

TEST(group_is_capped) {
    Model m(ModelConfig::tiny(), 1, torch::kCPU);
    for (u64 i = 0; i < 4; i++) m.add_expert(0, 0, i);
    EXPECT_ERROR(m.add_expert(0, 0, 9));
}

TEST(damaged_model_file_is_refused) {
    Model m(ModelConfig::tiny(), 1, torch::kCPU);
    std::string path = tmp() + "/m.safetensors";
    m.save(path);
    std::string raw = read_file(path);
    write_file(path, raw.substr(0, raw.size() / 2));
    EXPECT_ERROR(Model::load(path, torch::kCPU));
    write_file(path, std::string("not a model"));
    EXPECT_ERROR(Model::load(path, torch::kCPU));
}

// ---- text generation -------------------------------------------------------------
TEST(cached_generation_matches_the_full_model) {
    // With temperature 0 the next token is the most likely one, so generating token by token
    // with stored keys and values must give the same text as running the whole sequence again.
    Model m(ModelConfig::tiny(), 4, torch::kCPU);
    std::vector<int64_t> prompt = {5, 17, 200, 31, 8};
    GenOptions opt;
    opt.max_new = 12, opt.temperature = 0;
    std::vector<int64_t> fast = m.generate(prompt, opt), seq = prompt;
    EXPECT(fast.size() == 12);
    torch::NoGradGuard no_grad;
    for (int64_t want : fast) {
        Tensor l = m.forward(tensor_i64(seq).view({1, -1}), 0).logits.select(0, 0).select(0, int64_t(seq.size()) - 1);
        // The two paths may differ in the last bits, so compare scores, not just the winner.
        EXPECT(l.max().item<double>() - l[want].item<double>() < 1e-4);
        seq.push_back(want);
    }
}

TEST(generation_is_repeatable_and_respects_its_limits) {
    Model m(ModelConfig::tiny(), 4, torch::kCPU);
    GenOptions opt;
    opt.max_new = 20, opt.seed = 9;
    std::vector<int64_t> a = m.generate({1, 2, 3}, opt);
    EXPECT(a == m.generate({1, 2, 3}, opt));
    opt.seed = 10;
    EXPECT(a != m.generate({1, 2, 3}, opt));
    opt.max_new = 500;                                  // more than the context can hold
    std::vector<int64_t> prompt(200, 7);                // longer than the context
    EXPECT(m.generate(prompt, opt).size() <= size_t(m.cfg.ctx));
    EXPECT_ERROR(m.generate({}, opt));
    EXPECT_ERROR(m.generate({99999}, opt));
    size_t seen = 0;
    opt.max_new = 20;
    m.generate({1}, opt, [&](int64_t) { return ++seen < 5; });      // the caller can stop it
    EXPECT(seen == 5);
}

// ---- crypto ----------------------------------------------------------------------
TEST(hybrid_signature_needs_both_parts) {
    Keys k = Keys::generate();
    std::string msg = "update";
    Bytes sig = k.sign(msg), pub = k.public_key();
    EXPECT(sig.size() == 64 + 3309 && pub.size() == 32 + 1952);
    EXPECT(verify(pub, msg, sig));
    EXPECT(!verify(pub, std::string("other"), sig));
    Bytes other = Keys::generate().sign(msg);
    EXPECT(!verify(pub, msg, join(View(sig.data(), 64), View(other.data() + 64, other.size() - 64))));   // ML-DSA part forged
    EXPECT(!verify(pub, msg, join(View(other.data(), 64), View(sig.data() + 64, sig.size() - 64))));     // Ed25519 part forged
    EXPECT(!verify(pub, msg, View(sig.data(), sig.size() - 1)));
}

TEST(keys_survive_saving_and_are_private) {
    std::string path = tmp() + "/k.key";
    Keys k = Keys::load_or_create(path);
    struct stat st;
    stat(path.c_str(), &st);
    EXPECT((st.st_mode & 0777) == 0600);
    EXPECT(verify(k.public_key(), std::string("x"), Keys::load(path).sign(std::string("x"))));
    EXPECT(Keys::load(path).address() == k.address());
}

TEST(merkle_proofs) {
    for (size_t n : {1, 2, 5, 8, 9}) {
        std::vector<Hash> leaves(n);
        for (size_t i = 0; i < n; i++) leaves[i].fill(uint8_t(i));
        Hash root = merkle_root(leaves), wrong;
        wrong.fill('x');
        for (size_t i = 0; i < n; i++) {
            Proof proof = merkle_proof(leaves, i);
            EXPECT(merkle_verify(root, i, leaves[i], proof));
            EXPECT(!merkle_verify(root, i, wrong, proof));
            EXPECT(!merkle_verify(root, (i + 1) % std::max<size_t>(n, 2), leaves[i], proof));
        }
    }
}

// Values made by an independent implementation (Python's hashlib and the `cryptography` package).
TEST(matches_the_python_reference) {
    json fx = json::parse(read_file(OSEI_FIXTURES));
    Tensors t;
    t["a"] = tensor_f32({0, 1, 2, 3, 4, 5}).view({2, 3});
    t["b"] = torch::tensor(std::vector<int8_t>{-3, 0, 7}, torch::kInt8);
    t["step"] = tensor_i64({42});
    EXPECT(hex(hash_tensors(t)) == fx["hash_tensors"]);
    std::vector<Hash> leaves(5);
    for (size_t i = 0; i < 5; i++) leaves[i].fill(uint8_t(i));
    EXPECT(hex(merkle_root(leaves)) == fx["merkle_root"]);
    Proof want;
    for (const auto& p : fx["merkle_proof_3"]) want.emplace_back(p[0].get<std::string>(), p[1].get<bool>());
    EXPECT(merkle_proof(leaves, 3) == want);
    Bytes pub = unhex(fx["public"]), sig = unhex(fx["sig"]);
    EXPECT(verify(pub, fx["msg"].get<std::string>(), sig));          // a signature made by Python
    EXPECT(!verify(pub, std::string("something else"), sig));
    EXPECT(address(pub) == fx["address"]);
    for (const auto& c : fx["split_pool"]) {
        std::map<std::string, u128> scores;
        for (const auto& [k, v] : c["scores"].items()) scores[k] = u128_parse(v);
        EXPECT(json(split_pool(c["pool"], scores)) == c["out"]);
    }
}

// ---- rewards ---------------------------------------------------------------------
TEST(payouts_are_exact) {
    Rng rng(0);
    for (int round = 0; round < 500; round++) {
        std::map<std::string, u128> scores;
        u128 total = 0;
        size_t n = 1 + rng.below(8);
        for (size_t i = 0; i < n; i++) total += scores["w" + std::to_string(i)] = rng.below(3) == 0 ? rng.below(1'000'000'000'000) : 0;
        u64 pool = rng.below(10'000'000'000), paid = 0;
        auto out = split_pool(pool, scores);
        for (const auto& [k, v] : out) {
            paid += v;
            EXPECT(scores[k] > 0 || v == 0);
        }
        EXPECT(paid == (total > 0 ? pool : 0));
    }
    EXPECT_ERROR(split_pool(~u64(0), {{"a", ~u128(0)}}));      // too large to split exactly: refused, not wrapped
}

TEST(splitting_into_many_accounts_gains_nothing) {
    u64 one = split_pool(1'000'000'000, {{"me", 600}, {"rival", 400}})["me"];
    auto parts = split_pool(1'000'000'000, {{"me1", 200}, {"me2", 200}, {"me3", 200}, {"rival", 400}});
    EXPECT(std::llabs(int64_t(one) - int64_t(parts["me1"] + parts["me2"] + parts["me3"])) <= 3);
}

TEST(supply_is_capped) {
    u64 total = 0;
    for (u64 r = 0; r < 800; r++) total += emission(r, 50 * UNIT, 10);
    EXPECT(total <= 2 * 50 * UNIT * 10);
}

TEST(honest_work_wins_when_stake_is_high_enough) {
    double cost = 0.8, reward = 1.0;
    for (double p : {1.0, 0.5, 0.1, 0.05}) {
        double need = cost / p - reward;
        for (double c : {0.01, 0.3, 1.0}) {
            for (auto [stake, wins] : {std::pair<double, bool>{need + 0.01, true}, {need - 0.01, false}}) {
                double cheat = (1.0 - p * c) * reward - p * c * stake - (1.0 - c) * cost;
                EXPECT((reward - cost > cheat) == wins);
            }
        }
    }
}

// ---- gates -----------------------------------------------------------------------
TEST(clear_gain_passes_and_noise_does_not) {
    Rng rng(0);
    std::vector<double> old(64), better, noisy, worse, same;
    for (auto& x : old) x = 3.0 + rng.unit();
    for (double x : old) better.push_back(x - 0.05 - 0.01 * rng.unit());
    for (double x : old) noisy.push_back(x + 0.2 * (rng.unit() - 0.5));
    for (double x : old) worse.push_back(x + 0.1 + 0.001 * rng.unit());
    for (double x : old) same.push_back(x + 0.001 * rng.unit());
    EXPECT(improves(old, better));
    EXPECT(!improves(old, noisy));
    EXPECT(regresses(old, worse, 0.02));
    EXPECT(!regresses(old, same, 0.02));
}

TEST(quantize_round_trip_and_robust_mean) {
    Tensors base, fin;
    base["a"] = torch::zeros({1000});
    fin["a"] = torch::linspace(-0.5, 0.5, 1000);
    Tensors q = quantize(fin, base);
    EXPECT(q["a"].scalar_type() == torch::kInt8);
    EXPECT(max_diff(dequantize(q, "a"), fin["a"]) < 0.5 / 127.0);
    auto ones = [](double x) { return torch::ones({10}) * x; };
    EXPECT(robust_mean({ones(1.0), ones(1.1), ones(0.9), ones(1e6)}).max().item<double>() < 1.2);
}

TEST(a_fast_row_does_not_blur_the_others) {
    Tensors base, fin;
    base["w"] = torch::zeros({2, 100});
    Tensor small = torch::linspace(-0.001, 0.001, 100), big = torch::linspace(-1.0, 1.0, 100);
    fin["w"] = torch::stack({small, big}, 0);
    Tensor back = dequantize(quantize(fin, base), "w");
    EXPECT(max_diff(back.select(0, 0), small) < 0.001 / 127.0);      // the quiet row keeps its detail
    EXPECT(max_diff(back.select(0, 1), big) < 1.0 / 127.0);
}

// ---- a whole network -------------------------------------------------------------
TEST(training_gives_the_same_bits_twice) {
    auto run = [] {
        Node n = node();
        Model model = n.load_model();
        Task task = n.make_task(0, "w");
        task.seed = 7;      // the ledger's signatures differ between copies, so fix the seed
        Trainer tr(model, task, n.corpus());
        tr.run(8);
        return tr.state_hash();
    };
    EXPECT(run() == run());
}

TEST(honest_round_merges_and_pays_the_whole_pool) {
    Node n = node();
    RoundResult res = *n.run_round();
    EXPECT(res.merged && res.loss_after < res.loss_before);
    for (const auto& kv : res.workers) EXPECT(kv.second.ok);
    State st = n.verify();
    u64 sum = 0;
    for (const auto& kv : st.balances) sum += kv.second;
    EXPECT(sum == 50 * UNIT && st.burned == 0);
}

TEST(stop_and_resume_gives_the_same_result) {
    Node a = node(), b = node();
    Keys k = a.keys("miner-0");
    Task task = a.make_task(0, k.address());
    Commit whole = *a.work(task, k);
    // Run b with the same task, but stop it part-way first.
    Keys kb = b.keys("miner-0");
    Task task_b = task;
    task_b.worker = kb.address();
    std::string d = b.home + "/rounds/0/" + kb.address();
    {
        Model model = b.load_model();
        Trainer tr(model, task_b, b.corpus());
        make_dirs(d);
        tr.save_state(d + "/state_0.safetensors");
        std::vector<std::string> hashes = {hex(tr.state_hash())};
        tr.run(task.steps);
        tr.save_state(d + "/state_1.safetensors");
        hashes.push_back(hex(tr.state_hash()));
        write_json(d + "/hashes.json", hashes);
        tr.run(3);          // work that is lost when the miner stops
    }
    Commit resumed = *b.work(task_b, kb);
    EXPECT(resumed.body["root"] == whole.body["root"]);
    EXPECT(resumed.body["delta"] == whole.body["delta"]);
}

TEST(a_stop_request_ends_work_cleanly) {
    Node n = node();
    Keys k = n.keys("miner-0");
    n.stop->store(true);
    EXPECT(!n.work(n.make_task(0, k.address()), k));
    EXPECT(!n.run_round());
    n.stop->store(false);
    EXPECT(n.run_round()->merged);       // and the round picks up where it stopped
    n.verify();
}

using Tamper = std::function<void(Node&, const Task&, Commit&, const Keys&)>;
static std::vector<Node::Audit> audits(const Tamper& tamper) {
    Node n = node();
    Keys k = n.keys("miner-0");
    Task task = n.make_task(0, k.address());
    Commit commit = *n.work(task, k);
    if (tamper) tamper(n, task, commit, k);
    std::vector<Node::Audit> out;
    for (uint8_t i = 0; i < 12; i++) out.push_back(n.audit(task, commit, Bytes(32, i)));
    return out;
}

TEST(honest_work_always_passes_audit) {
    std::set<size_t> picked;
    for (const auto& a : audits({})) {
        EXPECT(a.ok);
        picked.insert(a.index);
    }
    EXPECT(picked.size() > 1);       // different intervals get picked
}

TEST(faked_interval_is_caught_when_audited) {
    // The worker skips interval 1: it copies state 1 forward and commits to that.
    auto res = audits([](Node& n, const Task& task, Commit& commit, const Keys& k) {
        std::string d = n.home + "/rounds/" + std::to_string(task.round) + "/" + task.worker;
        Tensors st = read_tensors(d + "/state_1.safetensors");
        st["step"] = tensor_i64({int64_t(2 * task.steps)});
        write_tensors(st, d + "/state_2.safetensors");
        auto hashes = read_json(d + "/hashes.json")->get<std::vector<std::string>>();
        hashes[2] = hex(hash_tensors(st));
        write_json(d + "/hashes.json", hashes);
        std::vector<Hash> leaves;
        for (const auto& h : hashes) leaves.push_back(hash_from_hex(h));
        commit.body["root"] = hex(merkle_root(leaves));
        resign(commit, k);
    });
    size_t hits = 0;
    for (const auto& a : res) {
        if (a.index == 1 || a.index == 2) {
            hits++;
            EXPECT(!a.ok);       // caught whenever a touched interval is audited
        } else {
            EXPECT(a.ok);        // so the chance of being caught is the share of intervals faked
        }
    }
    EXPECT(hits > 0);
}

TEST(swapped_update_is_always_caught) {
    auto res = audits([](Node& n, const Task& task, Commit& commit, const Keys& k) {
        std::string path = n.home + "/rounds/" + std::to_string(task.round) + "/" + task.worker + "/delta.safetensors";
        Tensors delta = read_tensors(path);
        std::string name = delta_names(delta)[0];
        delta[name] = delta[name].neg();
        write_tensors(delta, path);
        commit.body["delta"] = hex(hash_tensors(delta));
        resign(commit, k);
    });
    for (const auto& a : res) EXPECT(!a.ok);
}

TEST(forged_commitment_is_rejected) {
    for (const auto& a : audits([](Node&, const Task&, Commit& c, const Keys&) { c.body["tokens"] = 999999999; })) EXPECT(!a.ok);   // signature no longer fits
    for (const auto& a : audits([](Node&, const Task&, Commit& c, const Keys& k) {
             c.body["tokens"] = 999999999;      // a re-signed lie
             resign(c, k);
         })) {
        EXPECT(!a.ok);
    }
    for (const auto& a : audits([](Node&, const Task&, Commit& c, const Keys&) { c.body = "nonsense", c.sig = "zz"; })) EXPECT(!a.ok);
}

TEST(cheater_is_slashed_and_earns_nothing) {
    Node n = node();
    RoundResult res = *n.run_round([](Node& n, size_t w, const Task& task, Commit& commit, const Keys& k) {
        if (w != 1) return;
        std::string path = n.home + "/rounds/" + std::to_string(task.round) + "/" + task.worker + "/delta.safetensors";
        Tensors delta = read_tensors(path);
        for (const auto& name : delta_names(delta)) delta[name] = torch::full_like(delta[name], 127);
        write_tensors(delta, path);
        commit.body["delta"] = hex(hash_tensors(delta));
        resign(commit, k);
    });
    std::string good = n.keys("miner-0").address(), bad = n.keys("miner-1").address();
    State st = n.verify();
    EXPECT(!res.workers[bad].ok && res.merged);
    EXPECT(st.stakes[bad] == 0 && st.burned == 100 * UNIT);
    EXPECT(st.balances[bad] == 0);
    EXPECT(st.balances[good] == 50 * UNIT);
}

TEST(copied_update_earns_nothing) {
    Node n = node();
    // Both workers get the same shard and seed, so the second update is a copy of the first.
    Task first = n.make_task(0, "x");
    for (size_t w = 0; w < 2; w++) {
        Keys k = n.keys("miner-" + std::to_string(w));
        std::string d = n.home + "/rounds/0/" + k.address();
        make_dirs(d);
        Task t = first;
        t.id = "r0-w" + std::to_string(w), t.worker = k.address();
        write_json(d + "/task.json", t.to_json());
    }
    RoundResult res = *n.run_round();
    std::multiset<bool> uniq;
    for (const auto& kv : res.workers) uniq.insert(kv.second.unique);
    EXPECT(uniq == (std::multiset<bool>{false, true}));
    std::multiset<u64> bal;
    State st = n.verify();
    for (size_t w = 0; w < 2; w++) bal.insert(st.balances[n.keys("miner-" + std::to_string(w)).address()]);
    EXPECT(bal == (std::multiset<u64>{0, 50 * UNIT}));
}

static std::vector<std::string> lines_of(const std::string& path) {
    std::istringstream in(read_file(path));
    std::vector<std::string> out;
    for (std::string l; std::getline(in, l);) out.push_back(l);
    return out;
}

static void write_lines(const std::string& path, const std::vector<std::string>& lines, size_t n) {
    std::string text;
    for (size_t i = 0; i < n; i++) text += lines[i] + "\n";
    write_file(path, text);
}

TEST(tampered_ledger_is_detected) {
    Node n = node();
    n.run_round();
    std::string path = n.home + "/ledger.jsonl";
    auto lines = lines_of(path);
    json e = json::parse(lines.back());
    std::string addr = e["body"]["amounts"].begin().key();
    e["body"]["amounts"][addr] = e["body"]["amounts"][addr].get<u64>() + 1;
    lines.back() = e.dump();
    write_lines(path, lines, lines.size());
    EXPECT_ERROR(Ledger(path).state());
}

TEST(round_cannot_be_paid_twice) {
    Node n = node();
    n.run_round();
    n.ledger.append("payout", n.ledger.last("payout")->body, n.keys("validator"));
    EXPECT_ERROR(n.ledger.state());
    EXPECT_ERROR(n.ledger.state());     // and it stays refused
}

TEST(only_the_validator_can_write_to_the_ledger) {
    Node n = node();
    n.ledger.state();
    n.ledger.append("register", {{"address", "me"}, {"stake", 1'000'000 * UNIT}}, Keys::generate());
    EXPECT_ERROR(n.ledger.state());
}

TEST(crash_after_payout_does_not_replay_the_round) {
    Node n = node();
    n.run_round();
    n.net->round = 0;       // as if the note of the round was never written
    EXPECT(n.run_round()->round == 1);
    u64 sum = 0;
    for (const auto& kv : n.verify().balances) sum += kv.second;
    EXPECT(sum == 100 * UNIT);
}

TEST(crash_after_merge_does_not_punish_honest_miners) {
    Node n = node();
    n.run_round();
    // Pretend the program died after the merge was recorded but before the payout:
    // drop the payout entry, and leave round 0's task files behind with the old starting model.
    std::string path = n.home + "/ledger.jsonl";
    auto lines = lines_of(path);
    EXPECT(lines.back().find("\"type\":\"payout\"") != std::string::npos);
    write_lines(path, lines, lines.size() - 1);
    Node again(n.home, torch::kCPU);
    RoundResult res = *again.run_round();
    EXPECT(res.round == 0);
    for (const auto& kv : res.workers) EXPECT(kv.second.ok);
    State st = again.verify();
    EXPECT(st.burned == 0);
    for (const auto& kv : st.stakes) EXPECT(kv.second == 100 * UNIT);
}

TEST(swapped_model_file_is_detected) {
    Node n = node();
    n.run_round();
    Model m = n.load_model();
    {
        torch::NoGradGuard no_grad;
        Tensor(m.p("emb")).select(0, 0).select(0, 0).fill_(9.0);
    }
    m.save(n.model_path(n.net->version));
    EXPECT_ERROR(n.verify());
}

TEST(a_folder_is_free_again_after_unlock) {
    Node a = node();
    Node b(a.home, torch::kCPU);
    EXPECT(a.lock() && a.lock() && !b.lock());
    a.unlock();
    EXPECT(b.lock());
}

TEST(only_one_miner_per_folder) {
    Node a = node();
    Node b(a.home, torch::kCPU);
    EXPECT(a.lock());
    EXPECT(a.lock());
    EXPECT(!b.lock());
}

// ---- trial experts ---------------------------------------------------------------
TEST(rejected_trial_is_not_retried_straight_away) {
    Node n = node();
    Model model = n.load_model();
    n.net->history = std::vector<double>(9, 2.0);
    n.net->last_merged = true;
    n.net->round = 9;
    bool ready = n.want_growth(model, n.corpus());
    n.net->next_trial_round = 14;
    EXPECT(!n.want_growth(model, n.corpus()));
    n.net->round = 14;
    EXPECT(n.want_growth(model, n.corpus()) == ready);
}

TEST(trial_expert_is_added_trained_tested_and_settled) {
    Node n = node();
    n.net->params.trial_rounds = 1;
    n.net->params.trial_max_rounds = 1;
    n.run_round();
    Seqs seqs = n.corpus().gate_set(16);
    Model m = n.load_model();
    std::vector<double> before = seq_losses(m, seqs);
    n.start_trial(m, n.corpus());
    Model fresh = n.load_model();
    EXPECT(fresh.sizes() == sz({5}));
    EXPECT(seq_losses(fresh, seqs) == before);       // nothing changed
    n.run_round();                                  // trains the trial expert, then decides
    EXPECT(!n.net->trial);
    json last = n.ledger.last("model")->body;
    std::vector<size_t> sizes = n.load_model().sizes();
    EXPECT((sizes == sz({5}) && last["why"] == "trial expert accepted") || (sizes == sz({4}) && last["why"] == "trial expert removed"));
    n.verify();
}

TEST(trial_expert_trains_even_when_the_merge_is_refused) {
    Node n = node();
    n.run_round();
    Seqs seqs = n.corpus().gate_set(16);
    Model m = n.load_model();
    int64_t idx = int64_t(n.start_trial(m, n.corpus()));
    std::vector<double> before = seq_losses(m, seqs);
    Tensor w0 = m.p("blocks.1.moe.groups.0.w2").select(0, idx).detach().clone();
    n.net->params.tolerance_micro = -10'000'000;        // every merge is refused
    n.net->params.trial_rounds = 9;
    EXPECT(!n.run_round()->merged);
    Model m1 = n.load_model();
    EXPECT(max_diff(m1.p("blocks.1.moe.groups.0.w2").select(0, idx).detach(), w0) > 0.0);    // the trial expert learned
    EXPECT(seq_losses(m1, seqs) == before);                                                   // answers did not change
    EXPECT(n.ledger.last("model")->body["why"] == "trial expert trained");
    n.verify();
}

TEST(trial_expert_is_tested_again_until_it_passes_or_runs_out_of_rounds) {
    Node n = node();
    n.net->params.trial_rounds = 1;
    n.net->params.trial_max_rounds = 3;
    Model m = n.load_model();
    n.start_trial(m, n.corpus());
    u64 settled_after = 0;
    for (u64 round = 1; round <= 3 && !settled_after; round++) {
        n.run_round();
        if (!n.net->trial) {
            settled_after = round;
        } else {
            EXPECT(n.net->trial->age == round);          // still on trial, still switched off
            EXPECT(n.load_model().flags.enabled[0] == (std::vector<bool>{true, true, true, true, false}));
        }
    }
    EXPECT(settled_after >= 1);      // the trial must end by round 3
    json last = n.ledger.last("model")->body;
    EXPECT(last["rounds"] == settled_after);
    EXPECT(last["apart_micro"].get<int64_t>() > 0);
    if (last["why"] == "trial expert removed") EXPECT(settled_after == 3);       // it got every round it was promised
    n.verify();
}

TEST(trial_expert_learns_faster_than_the_settled_model) {
    struct Moved {
        double own, other;
        Hash hash;
    };
    auto moved = [](u64 trial_lr) -> Moved {
        Node n = node();
        Model m = n.load_model();
        int64_t idx = int64_t(n.start_trial(m, n.corpus()));
        Task task = n.make_task(0, "w");
        task.lr_micro = 100, task.trial_lr_micro = trial_lr, task.seed = 7;
        const char* name = "blocks.1.moe.groups.0.w2";
        Tensor own0 = m.p(name).select(0, idx).detach().clone(), other0 = m.p(name).select(0, 0).detach().clone();
        Trainer tr(m, task, n.corpus());
        tr.run(8);
        return {(m.p(name).select(0, idx).detach() - own0).norm().item<double>(), (m.p(name).select(0, 0).detach() - other0).norm().item<double>(), tr.state_hash()};
    };
    Moved slow = moved(0), fast = moved(3000);
    EXPECT(fast.own > 5.0 * slow.own);
    EXPECT(std::fabs(slow.other - fast.other) < 0.5 * std::max(slow.other, 1e-9));    // the other experts keep the small rate
    EXPECT(moved(3000).hash == fast.hash);                                            // and the run still repeats bit for bit
}

TEST(learning_rate_recovers_after_steady_progress) {
    Node n = node();
    n.net->lr_shift = 1;
    n.net->params.lr_recover_after = 2;
    EXPECT(n.run_round()->merged);
    EXPECT(n.net->lr_shift == 1);
    EXPECT(n.run_round()->merged);
    EXPECT(n.net->lr_shift == 0);
}

TEST(refused_merge_clears_the_momentum) {
    Node n = node();
    n.run_round();
    std::string path = n.p("model/outer.safetensors");
    if (!exists(path)) write_tensors({{"emb", torch::zeros({2})}}, path);
    n.net->params.tolerance_micro = -10'000'000;
    EXPECT(!n.run_round()->merged);
    EXPECT(!exists(path));
}

TEST(bad_merge_is_rolled_back_and_pool_carries_over) {
    Node n = node();
    n.net->params.tolerance_micro = -10'000'000;        // every candidate counts as a regression
    EXPECT(!n.run_round()->merged);
    EXPECT(n.net->version == 0);
    State st = n.verify();
    u64 sum = 0;
    for (const auto& kv : st.balances) sum += kv.second;
    EXPECT(sum == 0 && st.carry == 50 * UNIT);
    EXPECT(n.net->lr_shift == 1);                        // the next round takes smaller steps
    EXPECT(n.make_task(0, "w").lr_micro == 1500);
    n.net->params.tolerance_micro = 20'000;
    n.run_round();
    sum = 0;
    for (const auto& kv : n.verify().balances) sum += kv.second;
    EXPECT(sum == 100 * UNIT);
}

TEST(growth_waits_for_a_real_plateau) {
    Node n = node();
    Model model = n.load_model();
    n.net->history = {2.0, 2.0, 2.0};                            // flat, but too short to judge
    EXPECT(!n.want_growth(model, n.corpus()));
    n.net->history = {3.0, 2.8, 2.6, 2.4, 2.2, 2.0, 1.8, 1.6};    // still improving: no growth
    EXPECT(!n.want_growth(model, n.corpus()));
    // Small gains, under 1% in all, but still coming: the model is learning slowly, not full.
    n.net->history = {2.0, 2.0, 1.999, 1.999, 1.998, 1.998, 1.997, 1.997};
    EXPECT(!n.want_growth(model, n.corpus()));
    n.net->history = std::vector<double>(8, 2.0);                 // flat for the whole window
    n.net->params.max_experts = 4;                                // but the model is at its size limit
    EXPECT(!n.want_growth(model, n.corpus()));
}

TEST(learning_rate_goes_down_after_a_harmful_step_and_up_after_a_timid_one) {
    Node n = node();
    n.net->params.tolerance_micro = -10'000'000;        // every step counts as harmful
    n.net->lr_shift = 2;
    EXPECT(!n.run_round()->merged);
    EXPECT(n.net->lr_shift == 3);
    // The rule itself: down after harm (to a floor), back up after a step that was only too small.
    EXPECT(shift_after_refusal(2, true, 6) == 3 && shift_after_refusal(6, true, 6) == 6);
    EXPECT(shift_after_refusal(2, false, 6) == 1 && shift_after_refusal(0, false, 6) == 0);
}

TEST(corpus_batches_are_repeatable_and_held_back_data_is_separate) {
    Node n = node();
    const Corpus& c = n.corpus();
    EXPECT(c.batch(1, {0}, 5, 9, 8) == c.batch(1, {0}, 5, 9, 8));
    EXPECT(c.batch(1, {0}, 5, 9, 8) != c.batch(1, {0}, 5, 10, 8));
    EXPECT(c.suites(8).size() == 3);
}

// ---- tokenizer and data structures -----------------------------------------------
TEST(tokenizer_round_trips_any_text) {
    std::string dir = tmp(), text;
    for (int i = 0; i < 400; i++) text += "The little cat sat on the mat. Then the cat ran to the big red hat!\n<|endoftext|>\n";
    write_file(dir + "/t.txt", text);
    Tokenizer tok = Tokenizer::train(dir + "/t.txt", 300);
    EXPECT(tok.vocab() > 257 && tok.vocab() <= 300);
    tok.save(dir + "/tok.json");
    Tokenizer again = Tokenizer::load(dir + "/tok.json");
    std::string odd = "Caf\xc3\xa9 12345678  <| x\t\n\xff\x00z";
    odd += std::string(1, '\0') + "the cat<|endoftext|>the hat";
    EXPECT(again.decode(again.encode("the cat sat")) == "the cat sat");
    std::string want = odd;
    want.erase(want.find("<|endoftext|>"), 13);         // the end mark is a token of its own and decodes to nothing
    EXPECT(again.decode(again.encode(odd)) == want);
    EXPECT(again.encode(odd) == tok.encode(odd));
    auto ids = again.encode("the cat<|endoftext|>");
    EXPECT(ids.back() == Tokenizer::END);
    EXPECT(again.encode("the cat sat on the mat").size() < 22);      // merges were learned
    EXPECT(Tokenizer::train(dir + "/t.txt", 300).encode(text) == tok.encode(text));     // training is repeatable
    write_file(dir + "/bad.json", std::string("{\"type\":\"osei-bpe\",\"merges\":[[70000,1]]}"));
    EXPECT_ERROR(Tokenizer::load(dir + "/bad.json"));
}

TEST(trie_finds_words_by_prefix) {
    Trie t;
    for (const char* w : {"status", "stop", "mine", "verify"}) t.insert(w);
    EXPECT(t.complete("st") == (std::vector<std::string>{"status", "stop"}));
    EXPECT(t.complete("m") == (std::vector<std::string>{"mine"}));
    EXPECT(t.complete("x").empty());
    EXPECT(t.complete("").size() == 4);
}

TEST(cache_drops_the_entry_used_longest_ago) {
    LruCache<std::string, int> c(2);
    c.put("a", 1);
    c.put("b", 2);
    EXPECT(*c.get("a") == 1);
    c.put("c", 3);                  // "b" was used longest ago
    EXPECT(!c.get("b") && c.get("a") && c.get("c") && c.size() == 2);
    c.put("a", 9);
    EXPECT(*c.get("a") == 9);
}

TEST(search_ranks_the_best_match_first) {
    Bm25 b;
    b.add("mine rounds train the model and earn coins");
    b.add("verify check the ledger and the model file");
    b.add("show status balance coins");
    EXPECT(b.search("please check my ledger", 2).at(0).second == 1);
    EXPECT(b.search("how many coins did I earn", 1).at(0).second == 0);
    EXPECT(b.search("zebra", 3).empty());
    EXPECT(b.search("coins", 5).size() == 2);
}

// ---- chat, agent and web server ----------------------------------------------------
// A toy network made from real text, so it has a tokenizer.
static std::string text_network() {
    static std::string base;
    if (base.empty()) {
        base = "/tmp/osei-test-" + std::to_string(getpid()) + "-text";
        make_dirs(base + "/data");
        std::string text;
        Rng rng(1);
        const char* words[] = {"the", "cat", "dog", "sat", "ran", "big", "red", "hat", "mat", "and", "saw", "a", "happy", "little"};
        for (int i = 0; i < 30000; i++) text += std::string(words[rng.below(14)]) + (rng.below(9) == 0 ? ".\n<|endoftext|>\n" : " ");
        write_file(base + "/t.txt", text);
        Tokenizer tok = Tokenizer::train(base + "/t.txt", 512);
        tok.save(base + "/data/tokenizer.json");
        tok.encode_file(base + "/t.txt", base + "/data/tokens.bin");
        Node(base, torch::kCPU).init(ModelConfig::tiny(), 2, 0, test_params());
    }
    std::string d = tmp();
    copy_dir(base, d);
    return d;
}

TEST(replies_are_repeatable_signed_and_checkable) {
    std::string home = text_network();
    Chat chat(home, torch::kCPU);
    EXPECT(chat.problem().empty());
    GenOptions opt;
    opt.max_new = 16, opt.seed = 5;
    std::string streamed;
    Chat::Reply a = chat.ask("the cat", opt, [&](const std::string& piece) {
        streamed += piece;
        return true;
    });
    EXPECT(a.tokens > 0 && a.tokens <= 16 && streamed == a.text && !a.cached);
    EXPECT(Chat::matches(a.receipt, "the cat", a.text));
    EXPECT(!Chat::matches(a.receipt, "the dog", a.text));           // a receipt is for one prompt
    EXPECT(!Chat::matches(a.receipt, "the cat", a.text + "!"));     // and one reply
    json forged = a.receipt;
    forged["body"]["model"] = std::string(96, 'a');                 // claims another model wrote it
    EXPECT(!Chat::check_receipt(forged));
    EXPECT(!Chat::check_receipt(json::object()) && !Chat::check_receipt("x"));
    EXPECT(a.receipt["body"]["signer"] == Node(home, torch::kCPU).keys("miner-0").address());
    // Asking again gives the same text: first from the cache, then from a fresh start.
    Chat::Reply again = chat.ask("the cat", opt);
    EXPECT(again.cached && again.text == a.text);
    EXPECT(Chat(home, torch::kCPU).ask("the cat", opt).text == a.text);
    opt.seed = 6;
    EXPECT(!chat.ask("the cat", opt).cached);
    // A reply that the reader cut short is marked, and is not handed out later as the full answer.
    opt.seed = 9;
    Chat::Reply cut = chat.ask("the dog", opt, [](const std::string&) { return false; });
    EXPECT(cut.stopped && cut.tokens == 1);
    Chat::Reply full = chat.ask("the dog", opt);
    EXPECT(!full.cached && !full.stopped && full.tokens > 1);
    // Out-of-range settings are pulled into range, not trusted.
    opt.max_new = 1'000'000, opt.temperature = 99, opt.top_k = -3;
    EXPECT(chat.ask("the", opt).tokens <= 64);
    EXPECT_ERROR(chat.ask(std::string(30000, 'x'), opt));
}

TEST(chat_follows_the_model_as_it_is_mined) {
    std::string home = text_network();
    Chat chat(home, torch::kCPU);
    GenOptions opt;
    opt.max_new = 4;
    std::string before = chat.ask("the", opt).receipt["body"]["model"];
    Node n(home, torch::kCPU);
    n.run_round();
    json after = chat.ask("the", opt).receipt["body"];
    EXPECT(after["model"] != before && after["model"] == n.base_hash());      // the receipt names the model on the ledger
    EXPECT(!Chat(tmp(), torch::kCPU).problem().empty());                      // no network: a reason, not a crash
}

TEST(streamed_text_never_cuts_a_character_in_half) {
    std::string e_acute = "\xc3\xa9", euro = "\xe2\x82\xac";
    EXPECT(utf8_whole("ab") == 2);
    EXPECT(utf8_whole("ab" + e_acute) == 4);
    EXPECT(utf8_whole("ab" + e_acute.substr(0, 1)) == 2);
    EXPECT(utf8_whole("ab" + euro.substr(0, 2)) == 2);
    EXPECT(utf8_whole(euro) == 3);
    EXPECT(utf8_whole("") == 0);
}

static ToolBox toy_box() {
    ToolBox box;
    box.add({"status", "status", "Show the round, model size, experts and loss.", "state progress network info", false});
    box.add({"set", "set <name> <value>", "Change how replies are produced.", "setting option", false});
    box.add({"wallet", "wallet", "Show your address, coins and stake.", "balance coins money address earned", false});
    box.add({"mine", "mine [rounds]", "Train, audit, merge and earn test coins.", "train mining start rounds", true});
    box.add({"verify", "verify", "Replay the ledger and check the model file against it.", "check ledger consistent valid", false});
    return box;
}

TEST(agent_finds_the_tool_a_line_means) {
    ToolBox box = toy_box();
    Call c = box.resolve("/mine 3");
    EXPECT(c.how == Call::Exact && c.tool == "mine" && c.args == "3");
    c = box.resolve("  /ver  ");
    EXPECT(c.how == Call::Prefix && c.tool == "verify" && c.args.empty());
    c = box.resolve("/s");
    EXPECT(c.how == Call::Ambiguous && c.options == (std::vector<std::string>{"set", "status"}));
    EXPECT(box.resolve("/nope").how == Call::Unknown && box.resolve("/").how == Call::Unknown);
    c = box.resolve("how many coins do I have");
    EXPECT(c.how == Call::Guess && c.tool == "wallet");
    c = box.resolve("please check the ledger");
    EXPECT(c.how == Call::Guess && c.tool == "verify");
    c = box.resolve("mine 5 rounds");
    EXPECT(c.how == Call::Guess && c.tool == "mine" && c.args == "5");
    // Text for the model stays text: a long line, or one that points at no tool.
    EXPECT(box.resolve("Once upon a time there was a little girl who liked to check her coins every day").how == Call::Text);
    EXPECT(box.resolve("The cat sat on the mat").how == Call::Text);
    EXPECT(box.resolve("").how == Call::Text);
}

TEST(plans_split_into_steps) {
    EXPECT(split_plan(" /mine 2 ;; /verify; ") == (std::vector<std::string>{"/mine 2", "/verify"}));
    EXPECT(split_plan("").empty());
    EXPECT(split_plan("hello") == (std::vector<std::string>{"hello"}));
}

// Send raw bytes to the server and return everything it sends back.
static std::string http(uint16_t port, const std::string& request) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET, addr.sin_port = htons(port), addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    std::string out;
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0) {
        send(fd, request.data(), request.size(), MSG_NOSIGNAL);
        char buf[4096];
        for (ssize_t n; (n = recv(fd, buf, sizeof buf, 0)) > 0;) out.append(buf, size_t(n));
    }
    close(fd);
    return out;
}

TEST(web_server_answers_streams_and_refuses_bad_requests) {
    Server server(0);
    std::thread loop([&] {
        server.serve([](const Request& req, Response& res) {
            if (req.path == "/stream") {
                res.begin_stream("text/plain");
                res.write("one\n");
                res.write("two\n");
            } else if (req.path == "/boom") {
                throw std::runtime_error("secret detail");
            } else {
                res.send(200, "text/plain", req.method + " " + req.path + " " + req.header("x-test") + " " + req.body);
            }
        });
    });
    uint16_t port = server.port();
    std::string r = http(port, "POST /echo?x=1 HTTP/1.1\r\nHost: a\r\nX-Test: hi\r\nContent-Length: 4\r\n\r\nbody");
    EXPECT(r.find("200 OK") != std::string::npos && r.find("POST /echo hi body") != std::string::npos);
    r = http(port, "GET /stream HTTP/1.1\r\n\r\n");
    EXPECT(r.find("chunked") != std::string::npos && r.find("4\r\none\n\r\n4\r\ntwo\n\r\n0\r\n\r\n") != std::string::npos);
    r = http(port, "GET /boom HTTP/1.1\r\n\r\n");
    EXPECT(r.find("500") != std::string::npos && r.find("secret") == std::string::npos);     // errors do not leak details
    EXPECT(http(port, "nonsense\r\n\r\n").find("400") != std::string::npos);
    EXPECT(http(port, "POST / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n").find("400") != std::string::npos);
    EXPECT(http(port, "POST / HTTP/1.1\r\nContent-Length: -5\r\n\r\n").find("400") != std::string::npos);
    EXPECT(http(port, "GET / HTTP/1.1\r\n" + std::string(40000, 'a') + "\r\n\r\n").find("200") == std::string::npos);
    server.stop();
    loop.join();
}

// Made with the eth_account library: key 1 signing the text "hello" the way MetaMask does.
static const char* const ETH_HELLO_SIG = "e5ddc160e4c8f92de507c7db9b982d4f9b7197bfa421864aeadc586bc96b09ae0ba0c5b131650ae4994cff1839341d00f3735ef5abc62ac8fe2cf50f65208e2a1b";

TEST(metamask_link_needs_the_wallets_own_signature) {
    // The well-known address of the secret key 1 checks the address rule against Ethereum itself.
    Bytes one(32, 0);
    one[31] = 1;
    EXPECT(eth_address_of_key(one) == "0x7e5f4552091a69125d5dfcb7b8c2659029395bdf");
    EXPECT(hex(keccak256(Bytes())) == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470");
    // A signature made by a real wallet (key 1) over the text "hello".
    Bytes sig = unhex(std::string(ETH_HELLO_SIG));
    EXPECT(eth_recover("hello", sig) == eth_address_of_key(one));
    EXPECT(eth_recover("hellp", sig) != eth_address_of_key(one));
    Keys keys = Keys::generate();
    std::string eth = eth_address_of_key(one);
    EXPECT_ERROR(make_link(keys, eth, sig));                         // a signature over some other text
    EXPECT_ERROR(make_link(keys, "0x1234", sig));
    EXPECT_ERROR(eth_recover("hello", Bytes(65, 0)));
    EXPECT_ERROR(eth_recover("hello", Bytes(10, 1)));
    EXPECT(!check_link(json::object()) && !check_link("x"));
}

// ---- runner ----------------------------------------------------------------------
int main(int argc, char** argv) {
    setenv("CUDA_VISIBLE_DEVICES", "", 1);      // tests run on the CPU
    std::string only = argc > 1 ? argv[1] : "";
    int passed = 0, failed = 0;
    for (const TestCase& t : all_tests()) {
        if (!only.empty() && std::string(t.name).find(only) == std::string::npos) continue;
        try {
            t.fn();
            std::cout << "ok      " << t.name << std::endl;
            passed++;
        } catch (const std::exception& e) {
            std::cout << "FAILED  " << t.name << "\n        " << e.what() << std::endl;
            failed++;
        }
    }
    std::cout << "\n" << passed << " passed, " << failed << " failed" << std::endl;
    std::string cleanup = "rm -rf /tmp/osei-test-" + std::to_string(getpid()) + "-*";
    if (system(cleanup.c_str()) != 0) return 2;
    return failed ? 1 : 0;
}
