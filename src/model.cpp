// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include <unistd.h>

#include "engine.hpp"

namespace osei {
namespace {

const char* const PARTS[] = {"w1", "b1", "w2", "b2", "router"};
const char* const META = "__meta__";

struct Dtype {
    torch::ScalarType type;
    const char* file;    // name in a safetensors file
    const char* torch;   // name used when hashing
};
const Dtype DTYPES[] = {
    {torch::kFloat32, "F32", "torch.float32"}, {torch::kFloat64, "F64", "torch.float64"}, {torch::kInt64, "I64", "torch.int64"},
    {torch::kInt8, "I8", "torch.int8"},        {torch::kUInt8, "U8", "torch.uint8"},      {torch::kBool, "BOOL", "torch.bool"},
};

const Dtype& dtype_of(torch::ScalarType t) {
    for (const Dtype& d : DTYPES) {
        if (d.type == t) return d;
    }
    fail("unsupported tensor type");
}

Tensor on_cpu(const Tensor& t) { return t.detach().to(torch::kCPU).contiguous(); }

Tensor leaf(const std::vector<float>& data, const std::vector<int64_t>& shape, torch::Device device) {
    return torch::tensor(data).reshape(shape).to(device).set_requires_grad(true);
}

}  // namespace

void deterministic() {
    setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8", 0);
    at::globalContext().setBenchmarkCuDNN(false);
    at::globalContext().setDeterministicAlgorithms(true, false);
    if (!at::globalContext().deterministicAlgorithms()) fail("could not turn on deterministic mode");
}

torch::Device best_device() {
    deterministic();
    return torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
}

Tensor tensor_i64(const std::vector<int64_t>& v) { return torch::tensor(v, torch::kInt64); }
Tensor tensor_f32(const std::vector<float>& v) { return torch::tensor(v, torch::kFloat32); }

// ---- tensors on disk -----------------------------------------------------------
Hash hash_tensors(const Tensors& tensors) {
    Sha384 h;
    for (const auto& [name, raw] : tensors) {
        Tensor t = on_cpu(raw);
        std::string shape = "(";
        for (int64_t i = 0; i < t.dim(); i++) shape += (i ? ", " : "") + std::to_string(t.size(i));
        shape += t.dim() == 1 ? ",)" : ")";
        h.update(name + "|" + dtype_of(t.scalar_type()).torch + "|" + shape + "|");
        h.update(View(static_cast<const uint8_t*>(t.data_ptr()), t.nbytes()));
    }
    return h.finish();
}

// The safetensors format: 8 bytes of header length, a JSON header, then raw data.
void write_tensors(const Tensors& tensors, const std::string& path) {
    ojson header = ojson::object();
    std::vector<Tensor> data;
    size_t offset = 0;
    for (const auto& [name, raw] : tensors) {
        Tensor t = on_cpu(raw);
        header[name] = {{"dtype", dtype_of(t.scalar_type()).file}, {"shape", t.sizes().vec()}, {"data_offsets", {offset, offset + t.nbytes()}}};
        offset += t.nbytes();
        data.push_back(t);
    }
    std::string head = header.dump();
    head.resize((head.size() + 7) / 8 * 8, ' ');
    std::string tmp = path + ".tmp" + std::to_string(getpid());
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) fail("cannot write " + path);
    uint64_t n = head.size();
    bool ok = fwrite(&n, 8, 1, f) == 1 && fwrite(head.data(), 1, head.size(), f) == head.size();
    for (const Tensor& t : data) ok = ok && (t.nbytes() == 0 || fwrite(t.data_ptr(), 1, t.nbytes(), f) == t.nbytes());
    ok = (fclose(f) == 0) && ok;
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        fail("cannot write " + path);
    }
}

Tensors read_tensors(const std::string& path) {
    std::string raw = read_file(path);
    uint64_t n = 0;
    if (raw.size() < 8) fail(path + " is not a tensor file");
    memcpy(&n, raw.data(), 8);
    if (n > raw.size() - 8) fail(path + " is not a tensor file");
    json header = json::parse(raw.begin() + 8, raw.begin() + 8 + long(n), nullptr, false);
    if (!header.is_object()) fail(path + " is not a tensor file");
    const char* body = raw.data() + 8 + n;
    size_t body_len = raw.size() - 8 - n;
    Tensors out;
    for (const auto& [name, info] : header.items()) {
        if (name == "__metadata__") continue;
        std::string dt = info.at("dtype").get<std::string>();
        auto shape = info.at("shape").get<std::vector<int64_t>>();
        size_t a = info.at("data_offsets").at(0).get<size_t>(), b = info.at("data_offsets").at(1).get<size_t>();
        const Dtype* found = nullptr;
        for (const Dtype& d : DTYPES) {
            if (dt == d.file) found = &d;
        }
        if (!found) fail(path + ": unsupported type " + dt);
        int64_t count = 1;
        for (int64_t s : shape) {
            if (s < 0 || (s > 0 && count > std::numeric_limits<int64_t>::max() / s)) fail(path + ": bad shape");
            count *= s;
        }
        if (a > b || b > body_len || size_t(count) * torch::elementSize(found->type) != b - a) fail(path + ": bad tensor " + name);
        Tensor t = torch::empty(shape, torch::TensorOptions().dtype(found->type));
        if (b > a) memcpy(t.data_ptr(), body + a, b - a);
        out[name] = t;
    }
    return out;
}

// ---- model sizes ---------------------------------------------------------------
ModelConfig ModelConfig::small() {
    ModelConfig c;
    c.vocab = 4096, c.d = 256, c.layers = 4, c.heads = 4, c.dense_hidden = 1024, c.expert_hidden = 512;
    c.moe_layers = {1, 3}, c.ctx = 256;
    return c;
}

ModelConfig ModelConfig::micro() {
    ModelConfig c;
    c.vocab = 4096, c.d = 96, c.layers = 4, c.heads = 4, c.dense_hidden = 192, c.expert_hidden = 96;
    c.moe_layers = {1, 3}, c.ctx = 128;
    return c;
}

ModelConfig ModelConfig::tiny() {
    ModelConfig c;
    c.vocab = 512, c.d = 64, c.layers = 4, c.heads = 4, c.dense_hidden = 128, c.expert_hidden = 64;
    c.moe_layers = {1, 3}, c.ctx = 64;
    return c;
}

std::optional<ModelConfig> ModelConfig::preset(const std::string& name) {
    if (name == "full") return full();
    if (name == "small") return small();
    if (name == "micro") return micro();
    if (name == "tiny") return tiny();
    return std::nullopt;
}

bool ModelConfig::is_moe(int64_t layer) const { return std::find(moe_layers.begin(), moe_layers.end(), layer) != moe_layers.end(); }

ojson ModelConfig::to_json() const {
    return {{"vocab", vocab}, {"d", d}, {"layers", layers}, {"heads", heads}, {"dense_hidden", dense_hidden},
            {"expert_hidden", expert_hidden}, {"moe_layers", moe_layers}, {"group_size", group_size},
            {"max_group_size", max_group_size}, {"top_k", top_k}, {"ctx", ctx}};
}

ModelConfig ModelConfig::from_json(const json& j) {
    ModelConfig c;
    c.vocab = j.at("vocab"), c.d = j.at("d"), c.layers = j.at("layers"), c.heads = j.at("heads");
    c.dense_hidden = j.at("dense_hidden"), c.expert_hidden = j.at("expert_hidden");
    c.moe_layers = j.at("moe_layers").get<std::vector<int64_t>>();
    c.group_size = j.at("group_size"), c.max_group_size = j.at("max_group_size"), c.top_k = j.at("top_k"), c.ctx = j.at("ctx");
    if (c.vocab < 2 || c.vocab > 65536 || c.d < 2 || c.heads < 1 || c.d % c.heads || (c.d / c.heads) % 2 || c.layers < 1 ||
        c.dense_hidden < 1 || c.expert_hidden < 1 || c.top_k < 1 || c.ctx < 2 || c.group_size < size_t(c.top_k) ||
        c.max_group_size < c.group_size) {
        fail("bad model config");
    }
    return c;
}

std::optional<size_t> group_of(const std::string& name) {
    static const std::string tag = ".groups.";
    size_t at = name.find(tag);
    if (at == std::string::npos) return std::nullopt;
    size_t from = at + tag.size(), to = name.find('.', from);
    if (to == std::string::npos || to == from) return std::nullopt;
    return size_t(std::stoull(name.substr(from, to - from)));
}

// ---- building ------------------------------------------------------------------
Model::Model(const ModelConfig& c, u64 seed, torch::Device dev) : Model(c, Tensors{}, Flags{}, dev) {
    Rng rng(seed);
    int64_t d = c.d;
    float scale = 0.02f / std::sqrt(2.0f * float(c.layers));
    auto add = [&](const std::string& name, std::vector<int64_t> shape, float std, float fill) {
        size_t n = 1;
        for (int64_t s : shape) n *= size_t(s);
        params[name] = leaf(std > 0 ? rng.normal(n, std) : std::vector<float>(n, fill), shape, dev);
    };
    add("emb", {c.vocab, d}, 0.02f, 0);
    for (int64_t l = 0; l < c.layers; l++) {
        std::string b = "blocks." + std::to_string(l);
        add(b + ".ln1.w", {d}, 0, 1);
        add(b + ".ln1.b", {d}, 0, 0);
        add(b + ".qkv.w", {d, 3 * d}, 0.02f, 0);
        add(b + ".qkv.b", {3 * d}, 0, 0);
        add(b + ".proj.w", {d, d}, scale, 0);
        add(b + ".proj.b", {d}, 0, 0);
        add(b + ".ln2.w", {d}, 0, 1);
        add(b + ".ln2.b", {d}, 0, 0);
        if (c.is_moe(l)) {
            int64_t e = int64_t(c.group_size), hid = c.expert_hidden;
            std::string g = b + ".moe.groups.0";
            add(g + ".w1", {e, d, hid}, 0.02f, 0);
            add(g + ".b1", {e, hid}, 0, 0);
            add(g + ".w2", {e, hid, d}, scale, 0);
            add(g + ".b2", {e, d}, 0, 0);
            add(g + ".router", {e, d}, 0.02f, 0);
        } else {
            add(b + ".dense.fc1.w", {d, c.dense_hidden}, 0.02f, 0);
            add(b + ".dense.fc1.b", {c.dense_hidden}, 0, 0);
            add(b + ".dense.fc2.w", {c.dense_hidden, d}, scale, 0);
            add(b + ".dense.fc2.b", {d}, 0, 0);
        }
    }
    add("ln_f.w", {d}, 0, 1);
    add("ln_f.b", {d}, 0, 0);
    add("coarse", {1, d}, 0, 0);
    flags.enabled = {std::vector<bool>(c.group_size, true)};
    flags.trial = {std::vector<bool>(c.group_size, false)};
    flags.group_enabled = {true};
}

Model::Model(ModelConfig c, Tensors p, Flags f, torch::Device dev)
    : cfg(std::move(c)), params(std::move(p)), flags(std::move(f)), device(dev), half(dev.is_cuda()) {
    // Rotation tables for position (RoPE).
    int64_t dh = cfg.d / cfg.heads;
    std::vector<float> cos, sin;
    for (int64_t t = 0; t < cfg.ctx; t++) {
        for (int64_t i = 0; i < dh / 2; i++) {
            double a = double(t) / std::pow(10000.0, 2.0 * double(i) / double(dh));
            cos.push_back(float(std::cos(a)));
            sin.push_back(float(std::sin(a)));
        }
    }
    cos_ = torch::tensor(cos).reshape({cfg.ctx, dh / 2}).to(device);
    sin_ = torch::tensor(sin).reshape({cfg.ctx, dh / 2}).to(device);
}

// ---- structure -----------------------------------------------------------------
const Tensor& Model::p(const std::string& name) const {
    auto it = params.find(name);
    if (it == params.end()) fail("no parameter " + name);
    return it->second;
}

std::vector<size_t> Model::sizes() const {
    std::vector<size_t> out;
    for (const auto& g : flags.enabled) out.push_back(g.size());
    return out;
}

std::vector<std::string> Model::scope(size_t gid) const {
    std::vector<std::string> out;
    for (const auto& kv : params) {
        auto g = group_of(kv.first);
        if (!g || *g == gid) out.push_back(kv.first);
    }
    return out;
}

Count Model::count() const {
    int64_t core = 0, group0 = 0;
    for (const auto& [n, t] : params) {
        auto g = group_of(n);
        if (!g) core += t.numel();
        else if (*g == 0) group0 += t.numel();
    }
    size_t experts = 0;
    for (size_t s : sizes()) experts += s;
    int64_t expert = group0 / int64_t(sizes()[0]);
    return {core, expert, experts, core + expert * int64_t(experts), core + cfg.top_k * expert};
}

int64_t Model::count_for(const ModelConfig& c, const std::vector<size_t>& sizes) {
    int64_t d = c.d, l = c.layers, m = int64_t(c.moe_layers.size()), n = 0;
    for (size_t s : sizes) n += int64_t(s);
    int64_t core = c.vocab * d + l * (4 * d * d + 4 * d) + (l - m) * (2 * d * c.dense_hidden + c.dense_hidden + d) +
                   (2 * l + 1) * 2 * d + int64_t(sizes.size()) * d;
    int64_t expert = m * (2 * d * c.expert_hidden + c.expert_hidden + 2 * d);
    return core + n * expert;
}

// ---- forward -------------------------------------------------------------------
Tensor Model::lin(const Tensor& x, const std::string& name) const { return x.matmul(h(p(name + ".w"))) + h(p(name + ".b")); }

Tensor Model::norm(const Tensor& x, const std::string& name) const {
    return torch::layer_norm(x, {cfg.d}, p(name + ".w"), p(name + ".b"), 1e-5, false);
}

// Rotate pairs of values by an angle that depends on the position. x is [batch, heads, t, head size].
Tensor Model::rope(const Tensor& x, int64_t t, int64_t offset) const {
    Tensor y = x.view({x.size(0), x.size(1), t, x.size(3) / 2, 2});
    Tensor a = y.select(-1, 0), c = y.select(-1, 1);
    Tensor cos = h(cos_.narrow(0, offset, t)), sin = h(sin_.narrow(0, offset, t));
    return torch::stack({a * cos - c * sin, a * sin + c * cos}, -1).flatten(-2, -1);
}

Tensor Model::route(const Tensor& tokens, bool masked) const {
    Tensor pooled = p("emb").detach().index_select(0, tokens.flatten()).view({tokens.size(0), tokens.size(1), cfg.d}).mean(std::vector<int64_t>{1}, false, F);
    Tensor logits = pooled.matmul(p("coarse").t());
    if (!masked) return logits;
    std::vector<float> mask;
    for (bool on : flags.group_enabled) mask.push_back(on ? 0.0f : -std::numeric_limits<float>::infinity());
    return logits + tensor_f32(mask).to(device);
}

// The experts of one group. xf is [tokens, d]. Each token goes to its best k experts.
Tensor Model::experts(const Tensor& xf, const std::string& g, size_t gid, double trial_share, u64 seed, Tensor* balance, Tensor* load) const {
    const auto& enabled = flags.enabled[gid];
    const auto& trial = flags.trial[gid];
    int64_t n = int64_t(enabled.size()), on = std::count(enabled.begin(), enabled.end(), true);
    Tensor logits = xf.matmul(p(g + ".router").t());
    std::vector<float> mask;
    for (bool e : enabled) mask.push_back(e ? 0.0f : -std::numeric_limits<float>::infinity());
    Tensor masked = logits + tensor_f32(mask).to(device);
    int64_t k = std::min(cfg.top_k, on);
    auto [val, idx] = masked.topk(k, -1, true, true);
    auto t_it = std::find(trial.begin(), trial.end(), true);
    if (trial_share > 0.0 && t_it != trial.end()) {
        // For a share of tokens the trial expert competes like any other expert. Those tokens
        // train the model exactly as it will be if the expert is accepted; the rest train it as it is.
        mask[size_t(t_it - trial.begin())] = 0.0f;
        auto [val_with, idx_with] = (logits + tensor_f32(mask).to(device)).topk(k, -1, true, true);
        Rng rng(seed);
        std::vector<uint8_t> picks(size_t(xf.size(0)));
        for (auto& x : picks) x = rng.unit() < trial_share;
        Tensor pick = torch::tensor(picks).to(torch::kBool).to(device).unsqueeze(1);
        idx = torch::where(pick, idx_with, idx);
        val = torch::where(pick, val_with, val);
    }
    Tensor gates = torch::softmax(val, -1, F);
    Tensor xh = h(xf);
    const Tensor &w1 = p(g + ".w1"), &b1 = p(g + ".b1"), &w2 = p(g + ".w2"), &b2 = p(g + ".b2");
    Tensor out = torch::zeros(xf.sizes(), torch::TensorOptions().dtype(F).device(device));
    for (int64_t e = 0; e < n; e++) {
        Tensor hit = idx.eq(e);
        Tensor rows = hit.any(-1, false).nonzero().squeeze(-1);
        if (rows.size(0) == 0) continue;
        Tensor gate = (gates * hit.to(F)).sum(std::vector<int64_t>{-1}, true, F).index_select(0, rows);
        Tensor hid = torch::gelu(xh.index_select(0, rows).matmul(h(w1.select(0, e))) + h(b1.select(0, e)));
        Tensor y = (hid.matmul(h(w2.select(0, e))) + h(b2.select(0, e))).to(F) * gate;
        out = out.index_add(0, rows, y);
    }
    if (load) {
        Tensor share = torch::bincount(idx.select(1, 0), {}, n).to(F) / double(xf.size(0));
        *balance = *balance + (torch::softmax(masked, -1, F).mean(std::vector<int64_t>{0}, false, F) * share).sum(F) * double(on);
        *load = *load + share;
    }
    return out;
}

// The feed-forward half of a layer: experts in MoE layers, one dense block elsewhere.
Tensor Model::feed(int64_t l, const Tensor& hf, size_t gid, double trial_share, u64 seed, Tensor* balance, Tensor* load) const {
    std::string b = "blocks." + std::to_string(l);
    if (!cfg.is_moe(l)) return lin(torch::gelu(lin(h(hf), b + ".dense.fc1")), b + ".dense.fc2").to(F);
    Tensor y = experts(hf.view({-1, cfg.d}), b + ".moe.groups." + std::to_string(gid), gid, trial_share,
                       seed ^ (u64(l) + 1) * 0x9E3779B97F4A7C15ULL, balance, load);
    return y.view(hf.sizes());
}

Out Model::forward(const Tensor& tokens, size_t gid, double trial_share, u64 seed) const {
    int64_t b = tokens.size(0), t = tokens.size(1), d = cfg.d, nh = cfg.heads;
    Tensor x = torch::embedding(p("emb"), tokens);
    Tensor balance = torch::zeros({}, torch::TensorOptions().dtype(F).device(device));
    Tensor load = torch::zeros({int64_t(flags.enabled[gid].size())}, torch::TensorOptions().dtype(F).device(device));
    for (int64_t l = 0; l < cfg.layers; l++) {
        std::string blk = "blocks." + std::to_string(l);
        Tensor qkv = lin(h(norm(x, blk + ".ln1")), blk + ".qkv").view({b, t, 3, nh, d / nh}).permute({2, 0, 3, 1, 4});
        Tensor q = rope(qkv.select(0, 0), t), k = rope(qkv.select(0, 1), t), v = qkv.select(0, 2);
        Tensor a = torch::scaled_dot_product_attention(q, k, v, {}, 0.0, true);
        x = x + lin(a.transpose(1, 2).reshape({b, t, d}), blk + ".proj").to(F);
        x = x + feed(l, norm(x, blk + ".ln2"), gid, trial_share, seed, &balance, &load);
    }
    double m = double(cfg.moe_layers.size());
    Tensor logits = h(norm(x, "ln_f")).matmul(h(p("emb")).t()).to(F);
    return {logits, balance / m, load / m};
}

// ---- generation ----------------------------------------------------------------
// Keys and values of every earlier token, per layer. Buffers are made once at full
// length, so adding a token writes one slot and never copies the history.
struct Model::Cache {
    std::vector<Tensor> k, v;
    int64_t len = 0;
};

// Feed one token. Returns the scores for the next token.
Tensor Model::step(int64_t token, size_t gid, Cache& c) const {
    int64_t d = cfg.d, nh = cfg.heads, pos = c.len;
    Tensor x = p("emb").select(0, token).view({1, 1, d});
    for (int64_t l = 0; l < cfg.layers; l++) {
        std::string blk = "blocks." + std::to_string(l);
        Tensor qkv = lin(h(norm(x, blk + ".ln1")), blk + ".qkv").view({1, 1, 3, nh, d / nh}).permute({2, 0, 3, 1, 4});
        Tensor q = rope(qkv.select(0, 0), 1, pos);
        c.k[size_t(l)].narrow(2, pos, 1).copy_(rope(qkv.select(0, 1), 1, pos));
        c.v[size_t(l)].narrow(2, pos, 1).copy_(qkv.select(0, 2));
        // Only earlier tokens are stored, so no mask is needed.
        Tensor a = torch::scaled_dot_product_attention(q, c.k[size_t(l)].narrow(2, 0, pos + 1), c.v[size_t(l)].narrow(2, 0, pos + 1));
        x = x + lin(a.transpose(1, 2).reshape({1, 1, d}), blk + ".proj").to(F);
        x = x + feed(l, norm(x, blk + ".ln2"), gid, 0.0, 0, nullptr, nullptr);
    }
    c.len += 1;
    return h(norm(x, "ln_f")).matmul(h(p("emb")).t()).to(F).view({-1});
}

// Pick the next token. Only the k most likely are candidates; they are found with a
// partial sort, which is linear in the vocabulary size.
static int64_t sample(const std::vector<float>& logits, const GenOptions& opt, Rng& rng) {
    size_t n = logits.size();
    if (opt.temperature <= 0.0) return std::max_element(logits.begin(), logits.end()) - logits.begin();
    size_t k = opt.top_k > 0 ? std::min(size_t(opt.top_k), n) : n;
    std::vector<int64_t> order(n);
    for (size_t i = 0; i < n; i++) order[i] = int64_t(i);
    auto better = [&](int64_t a, int64_t b) { return logits[size_t(a)] != logits[size_t(b)] ? logits[size_t(a)] > logits[size_t(b)] : a < b; };
    std::partial_sort(order.begin(), order.begin() + long(k), order.end(), better);
    std::vector<double> prob(k);
    double top = logits[size_t(order[0])], total = 0;
    for (size_t i = 0; i < k; i++) total += prob[i] = std::exp((double(logits[size_t(order[i])]) - top) / opt.temperature);
    double r = rng.unit() * total;
    for (size_t i = 0; i < k; i++) {
        r -= prob[i];
        if (r <= 0) return order[i];
    }
    return order[k - 1];
}

std::vector<int64_t> Model::generate(const std::vector<int64_t>& prompt_in, const GenOptions& opt,
                                     const std::function<bool(int64_t)>& on_token) const {
    torch::NoGradGuard no_grad;
    if (prompt_in.empty()) fail("the prompt is empty");
    // Keep the end of a long prompt, and leave room for at least a few new tokens.
    size_t keep = std::min(prompt_in.size(), size_t(cfg.ctx) - std::min<size_t>(size_t(cfg.ctx) / 2, std::max<size_t>(opt.max_new, 1)));
    std::vector<int64_t> prompt(prompt_in.end() - long(keep), prompt_in.end());
    for (int64_t t : prompt) {
        if (t < 0 || t >= cfg.vocab) fail("token out of range");
    }
    size_t gid = size_t(route(tensor_i64(prompt).view({1, -1}).to(device), true).argmax(-1).item<int64_t>());
    Cache cache;
    auto opts = torch::TensorOptions().dtype(half ? torch::kBFloat16 : F).device(device);
    for (int64_t l = 0; l < cfg.layers; l++) {
        cache.k.push_back(torch::zeros({1, cfg.heads, cfg.ctx, cfg.d / cfg.heads}, opts));
        cache.v.push_back(torch::zeros({1, cfg.heads, cfg.ctx, cfg.d / cfg.heads}, opts));
    }
    Tensor logits;
    for (int64_t t : prompt) logits = step(t, gid, cache);
    Rng rng(opt.seed);
    std::vector<int64_t> out;
    while (out.size() < opt.max_new && cache.len < cfg.ctx) {
        Tensor cpu = logits.to(torch::kCPU);
        std::vector<float> scores(cpu.data_ptr<float>(), cpu.data_ptr<float>() + cpu.numel());
        int64_t next = sample(scores, opt, rng);
        if (next == opt.stop) break;
        out.push_back(next);
        if (on_token && !on_token(next)) break;
        if (out.size() < opt.max_new && cache.len < cfg.ctx) logits = step(next, gid, cache);
    }
    return out;
}

// ---- growth --------------------------------------------------------------------
std::vector<std::string> Model::moe_groups(size_t gid) const {
    std::vector<std::string> out;
    for (int64_t l : cfg.moe_layers) out.push_back("blocks." + std::to_string(l) + ".moe.groups." + std::to_string(gid));
    return out;
}

// Add one trial expert to a group. The model's answers do not change.
// It starts as a slightly changed copy of expert `src`, router score included, so it first
// shares that expert's tokens and can then drift apart. It is switched off for normal use.
size_t Model::add_expert(size_t gid, size_t src, u64 seed) {
    if (sizes().at(gid) >= cfg.max_group_size) fail("group is full");
    Rng rng(seed);
    for (const std::string& g : moe_groups(gid)) {
        for (const char* part : PARTS) {
            std::string name = g + "." + part;
            Tensor old = p(name).detach();
            Tensor row = old.narrow(0, int64_t(src), 1).clone();
            float sd = std::max(float(row.std().item<double>()), 1e-3f) * 0.01f;
            row = row + torch::tensor(rng.normal(size_t(row.numel()), sd)).reshape(row.sizes()).to(device);
            params[name] = torch::cat({old, row}, 0).set_requires_grad(true);
        }
    }
    flags.enabled[gid].push_back(false);
    flags.trial[gid].push_back(true);
    return sizes()[gid] - 1;
}

void Model::accept_expert(size_t gid, size_t idx) {
    flags.enabled.at(gid).at(idx) = true;
    flags.trial.at(gid).at(idx) = false;
}

// Drop an expert: a rejected trial, or one that is no longer used.
void Model::remove_expert(size_t gid, size_t idx) {
    std::vector<int64_t> keep;
    int64_t left = 0;
    for (size_t i = 0; i < sizes().at(gid); i++) {
        if (i == idx) continue;
        keep.push_back(int64_t(i));
        left += flags.enabled[gid][i];
    }
    if (left < cfg.top_k) fail("a group needs at least top_k working experts");
    Tensor keep_t = tensor_i64(keep).to(device);
    for (const std::string& g : moe_groups(gid)) {
        for (const char* part : PARTS) {
            std::string name = g + "." + part;
            params[name] = p(name).detach().index_select(0, keep_t).set_requires_grad(true);
        }
    }
    flags.enabled[gid].erase(flags.enabled[gid].begin() + long(idx));
    flags.trial[gid].erase(flags.trial[gid].begin() + long(idx));
}

// Add a new group as a copy of an existing one. It starts switched off.
size_t Model::add_group(size_t src) {
    size_t fresh = n_groups();
    auto from = moe_groups(src), to = moe_groups(fresh);
    for (size_t i = 0; i < from.size(); i++) {
        for (const char* part : PARTS) params[to[i] + "." + part] = p(from[i] + "." + part).detach().clone().set_requires_grad(true);
    }
    Tensor coarse = p("coarse").detach();
    params["coarse"] = torch::cat({coarse, coarse.narrow(0, int64_t(src), 1).clone()}, 0).set_requires_grad(true);
    flags.enabled.push_back(flags.enabled[src]);
    flags.trial.push_back(flags.trial[src]);
    flags.group_enabled.push_back(false);
    return fresh;
}

// ---- files ---------------------------------------------------------------------
Tensors Model::tensors() const {
    Tensors out;
    for (const auto& [n, t] : params) out[n] = t.detach().to(torch::kCPU);
    ojson f = ojson::object();
    f["enabled"] = flags.enabled;
    f["trial"] = flags.trial;
    f["group_enabled"] = flags.group_enabled;
    std::string meta = ojson{{"config", cfg.to_json()}, {"flags", f}}.dump();
    out[META] = torch::tensor(std::vector<uint8_t>(meta.begin(), meta.end()));
    return out;
}

void Model::save(const std::string& path) const { write_tensors(tensors(), path); }

Model Model::load(const std::string& path, torch::Device device) {
    Tensors all = read_tensors(path);
    auto it = all.find(META);
    if (it == all.end() || it->second.scalar_type() != torch::kUInt8) fail(path + " is not an OSEI model file");
    json meta = json::parse(it->second.data_ptr<uint8_t>(), it->second.data_ptr<uint8_t>() + it->second.numel(), nullptr, false);
    if (meta.is_discarded()) fail(path + " is not an OSEI model file");
    Flags f;
    try {
        f.enabled = meta.at("flags").at("enabled").get<std::vector<std::vector<bool>>>();
        f.trial = meta.at("flags").at("trial").get<std::vector<std::vector<bool>>>();
        f.group_enabled = meta.at("flags").at("group_enabled").get<std::vector<bool>>();
        ModelConfig cfg = ModelConfig::from_json(meta.at("config"));
        if (f.enabled.empty() || f.enabled.size() != f.trial.size() || f.enabled.size() != f.group_enabled.size()) fail("bad flags");
        Tensors params;
        for (auto& [n, t] : all) {
            if (n != META) params[n] = t.to(device).set_requires_grad(true);
        }
        // The file is checked against the config, so a damaged file fails here and not mid-run.
        Model fresh_shape(cfg, std::move(params), f, device);
        for (size_t g = 0; g < f.enabled.size(); g++) {
            if (f.enabled[g].size() != f.trial[g].size()) fail("bad flags");
            for (const std::string& name : fresh_shape.moe_groups(g)) {
                if (fresh_shape.p(name + ".router").size(0) != int64_t(f.enabled[g].size())) fail("bad flags");
            }
        }
        if (fresh_shape.p("emb").sizes() != torch::IntArrayRef({cfg.vocab, cfg.d})) fail("bad shapes");
        return fresh_shape;
    } catch (const json::exception&) {
        fail(path + " is not an OSEI model file");
    }
}

}  // namespace osei
