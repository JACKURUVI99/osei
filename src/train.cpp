// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
#include <algorithm>
#include <chrono>
#include <cmath>

#include <unistd.h>

#include "engine.hpp"

namespace osei {
namespace {

// AdamW settings. They are part of the protocol: every worker must use the same ones.
const double B1 = 0.9, B2 = 0.95, EPS = 1e-8, DECAY = 0.01, CLIP = 1.0;

u64 step_seed(u64 seed, u64 step) {
    Hash h = sha384({be64(seed), be64(step)});
    return read_be64(h.data());
}

// Lower end of the confidence range for the mean of a - b.
double lower_bound(const std::vector<double>& a, const std::vector<double>& b, double z) {
    if (a.size() != b.size() || a.size() < 2) fail("need two equal sets of at least 2 losses");
    std::vector<double> d(a.size());
    for (size_t i = 0; i < a.size(); i++) d[i] = a[i] - b[i];
    double mu = mean(d), var = 0;
    for (double x : d) var += (x - mu) * (x - mu);
    var /= double(d.size()) - 1.0;
    return mu - z * std::sqrt(var) / std::sqrt(double(d.size()));
}

}  // namespace

json Task::to_json() const {
    return {{"id", id}, {"round", round}, {"worker", worker}, {"gid", gid}, {"shard", shard}, {"seed", seed}, {"base", base},
            {"intervals", intervals}, {"steps", steps}, {"batch", batch}, {"lr_micro", lr_micro}, {"warmup", warmup},
            {"trial_share_milli", trial_share_milli}, {"trial_lr_micro", trial_lr_micro}, {"replay", replay}};
}

Task Task::from_json(const json& j) {
    Task t;
    t.id = j.at("id"), t.round = j.at("round"), t.worker = j.at("worker"), t.gid = j.at("gid"), t.shard = j.at("shard");
    t.seed = j.at("seed"), t.base = j.at("base"), t.intervals = j.at("intervals"), t.steps = j.at("steps"), t.batch = j.at("batch");
    t.lr_micro = j.at("lr_micro"), t.warmup = j.at("warmup"), t.trial_share_milli = j.at("trial_share_milli");
    t.trial_lr_micro = j.value("trial_lr_micro", u64(0));
    t.replay = j.at("replay").get<std::vector<size_t>>();
    return t;
}

Trainer::Trainer(const Model& model, Task t, const Corpus& corpus) : task(std::move(t)), model_(model), corpus_(corpus) {
    names_ = model.scope(task.gid);
    for (const auto& n : names_) {
        params_.push_back(model.p(n));
        m_.push_back(torch::zeros_like(params_.back()).set_requires_grad(false));
        v_.push_back(torch::zeros_like(params_.back()).set_requires_grad(false));
    }
}

Tensors Trainer::state() const {
    Tensors out;
    out["step"] = tensor_i64({int64_t(step)});
    for (size_t i = 0; i < names_.size(); i++) {
        out["w." + names_[i]] = params_[i].detach();
        out["m." + names_[i]] = m_[i];
        out["v." + names_[i]] = v_[i];
    }
    return out;
}

Tensors Trainer::weights() const {
    Tensors out;
    for (size_t i = 0; i < names_.size(); i++) out[names_[i]] = params_[i].detach();
    return out;
}

void Trainer::save_state(const std::string& path) const { write_tensors(state(), path); }

void Trainer::load_state(const std::string& path) {
    Tensors st = read_tensors(path);
    auto get = [&](const std::string& k) -> const Tensor& {
        auto it = st.find(k);
        if (it == st.end()) fail("state is missing " + k);
        return it->second;
    };
    const Tensor& s = get("step");
    if (s.scalar_type() != torch::kInt64 || s.numel() != 1 || s.item<int64_t>() < 0) fail("state has a bad step");
    // Check everything before changing anything, so a bad file leaves the trainer untouched.
    for (size_t i = 0; i < names_.size(); i++) {
        for (const char* key : {"w.", "m.", "v."}) {
            const Tensor& src = get(key + names_[i]);
            if (src.sizes() != params_[i].sizes() || src.scalar_type() != params_[i].scalar_type()) fail("state does not fit the model: " + names_[i]);
        }
    }
    torch::NoGradGuard no_grad;
    step = u64(s.item<int64_t>());
    for (size_t i = 0; i < names_.size(); i++) {
        params_[i].copy_(get("w." + names_[i]).to(params_[i].device()));
        m_[i].copy_(get("m." + names_[i]).to(m_[i].device()));
        v_[i].copy_(get("v." + names_[i]).to(v_[i].device()));
    }
}

bool Trainer::run(size_t n, const std::function<bool()>& stop, const OnStep& on_step) {
    const Task& t = task;
    int64_t ctx = int64_t(corpus_.ctx);
    double lr0 = double(t.lr_micro) / 1e6, trial_lr0 = double(t.trial_lr_micro) / 1e6;
    // The trial expert's own rows, if there is one and it has its own learning rate.
    const auto& trial = model_.flags.trial[t.gid];
    auto trial_it = std::find(trial.begin(), trial.end(), true);
    int64_t trial_row = trial_it != trial.end() && trial_lr0 > lr0 ? trial_it - trial.begin() : -1;
    std::string group_tag = ".moe.groups." + std::to_string(t.gid) + ".";
    for (size_t done = 0; done < n; done++) {
        if (stop && stop()) return false;
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int64_t> rows = corpus_.batch(t.shard, t.replay, t.seed, step, t.batch);
        Tensor tokens = tensor_i64(rows).view({int64_t(t.batch), ctx + 1}).to(model_.device);
        Tensor inp = tokens.narrow(1, 0, ctx), tgt = tokens.narrow(1, 1, ctx);
        Out out = model_.forward(inp, t.gid, double(t.trial_share_milli) / 1000.0, step_seed(t.seed, step));
        Tensor loss = torch::nll_loss(torch::log_softmax(out.logits.view({-1, model_.cfg.vocab}), -1, F), tgt.reshape({-1}));
        // Two small extra terms: spread tokens over the experts, and teach the group router.
        Tensor want = torch::full({int64_t(t.batch)}, int64_t(t.gid), torch::TensorOptions().dtype(torch::kInt64).device(model_.device));
        Tensor total = loss + out.balance * 0.01 + torch::nll_loss(torch::log_softmax(model_.route(inp, false), -1, F), want) * 0.1;
        std::vector<Tensor> grads = torch::autograd::grad({total}, params_);
        double sq = 0;
        for (const Tensor& g : grads) sq += (g * g).sum(torch::kFloat64).item<double>();
        double scale = std::min(CLIP / (std::sqrt(sq) + 1e-6), 1.0);
        step += 1;
        double warm = std::min(double(step) / double(std::max<u64>(t.warmup, 1)), 1.0);
        double lr = lr0 * warm;
        double c1 = 1.0 - __builtin_powi(B1, int(step)), c2 = 1.0 - __builtin_powi(B2, int(step));
        {
            torch::NoGradGuard no_grad;
            for (size_t i = 0; i < params_.size(); i++) {
                Tensor g = grads[i] * scale;
                m_[i] *= B1;
                m_[i] += g * (1.0 - B1);
                v_[i] *= B2;
                v_[i] += g * g * (1.0 - B2);
                if (params_[i].dim() >= 2) params_[i] *= 1.0 - lr * DECAY;
                Tensor update = m_[i] / ((v_[i] / c2).sqrt() + EPS);
                params_[i] -= update * (lr / c1);
                if (trial_row >= 0 && names_[i].find(group_tag) != std::string::npos) {
                    // The trial expert's rows take the larger step.
                    params_[i].narrow(0, trial_row, 1) -= update.narrow(0, trial_row, 1) * ((trial_lr0 * warm - lr) / c1);
                }
            }
        }
        if (on_step) {
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            on_step(step, loss.item<double>(), double(int64_t(t.batch) * ctx) / std::max(secs, 1e-9));
        }
    }
    return true;
}

std::vector<double> seq_losses(const Model& model, const Seqs& seqs, std::optional<size_t> gid) {
    torch::NoGradGuard no_grad;
    size_t m = seqs.first;
    std::vector<double> out(m, 0.0);
    if (m == 0) return out;
    int64_t width = int64_t(seqs.second.size() / m), ctx = width - 1;
    for (size_t start = 0; start < m; start += 16) {
        int64_t n = int64_t(std::min<size_t>(16, m - start));
        std::vector<int64_t> rows(seqs.second.begin() + long(start) * width, seqs.second.begin() + (long(start) + n) * width);
        Tensor tokens = tensor_i64(rows).view({n, width}).to(model.device);
        Tensor inp = tokens.narrow(1, 0, ctx), tgt = tokens.narrow(1, 1, ctx);
        std::vector<int64_t> groups(size_t(n), gid ? int64_t(*gid) : 0);
        if (!gid) {
            Tensor best = model.route(inp, true).argmax(-1).to(torch::kCPU);
            groups.assign(best.data_ptr<int64_t>(), best.data_ptr<int64_t>() + n);
        }
        std::vector<int64_t> uniq = groups;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (int64_t g : uniq) {
            std::vector<int64_t> sel;
            for (int64_t i = 0; i < n; i++) {
                if (groups[size_t(i)] == g) sel.push_back(i);
            }
            Tensor idx = tensor_i64(sel).to(model.device);
            Tensor logits = model.forward(inp.index_select(0, idx), size_t(g)).logits;
            Tensor lp = torch::log_softmax(logits, -1, F).gather(-1, tgt.index_select(0, idx).unsqueeze(-1));
            Tensor per = lp.squeeze(-1).to(torch::kFloat64).mean(std::vector<int64_t>{1}, false, torch::kFloat64).neg().to(torch::kCPU);
            for (size_t j = 0; j < sel.size(); j++) out[start + size_t(sel[j])] = per.data_ptr<double>()[j];
        }
    }
    return out;
}

double mean(const std::vector<double>& x) {
    double s = 0;
    for (double v : x) s += v;
    return s / double(x.size());
}

bool improves(const std::vector<double>& old, const std::vector<double>& fresh, double margin, double z) {
    return lower_bound(old, fresh, z) > margin;
}

bool regresses(const std::vector<double>& old, const std::vector<double>& fresh, double tolerance) {
    return lower_bound(fresh, old, Z) > tolerance;
}

// Measure speed, and check that two identical runs give identical bits.
json bench(const std::string& preset, size_t steps, size_t batch) {
    auto cfg = ModelConfig::preset(preset);
    if (!cfg) fail("unknown preset " + preset);
    torch::Device device = best_device();
    std::string dir = "/tmp/osei-bench-" + std::to_string(getpid());
    make_dirs(dir);
    synthetic(dir + "/t.bin", u64(cfg->vocab), std::max<size_t>(40 * size_t(cfg->ctx) * 20, 200000), 0);
    Corpus corpus(dir + "/t.bin", size_t(cfg->ctx));
    struct Run {
        std::string hash;
        double tps, loss;
    };
    auto run = [&]() -> Run {
        Model model(*cfg, 0, device);
        Task task;
        task.id = "b", task.worker = "w", task.shard = 1, task.seed = 1, task.base = "b", task.intervals = 1;
        task.steps = steps, task.batch = batch, task.lr_micro = 300, task.warmup = 20, task.replay = {0};
        Trainer tr(model, task, corpus);
        std::vector<double> speeds;
        double last = 0;
        tr.run(steps, {}, [&](u64, double loss, double tps) {
            speeds.push_back(tps);
            last = loss;
        });
        std::sort(speeds.begin(), speeds.end());
        return {hex(tr.state_hash()), speeds[speeds.size() / 2], last};
    };
    Run a = run(), b = run();
    remove_all(dir);
    Count c = Model(*cfg, 0, torch::kCPU).count();
    return {{"preset", preset}, {"device", device.is_cuda() ? "cuda" : "cpu"},
            {"parameters", {{"core", c.core}, {"expert", c.expert}, {"experts", c.experts}, {"total", c.total}, {"per_token", c.per_token}}},
            {"batch", batch}, {"context", cfg->ctx}, {"steps", steps}, {"tokens_per_sec", std::round(a.tps)},
            {"final_loss", a.loss}, {"same_bits_twice", a.hash == b.hash}, {"state_hash", a.hash.substr(0, 16)}};
}

}  // namespace osei
