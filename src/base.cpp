// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
#include "base.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <openssl/evp.h>
#include <openssl/rand.h>

namespace osei {

void fail(const std::string& msg) { throw Error(msg); }

// ---- bytes -------------------------------------------------------------------
std::string hex(View v) {
    static const char* d = "0123456789abcdef";
    std::string out(v.n * 2, '0');
    for (size_t i = 0; i < v.n; i++) {
        out[2 * i] = d[v.p[i] >> 4];
        out[2 * i + 1] = d[v.p[i] & 15];
    }
    return out;
}

Bytes unhex(const std::string& s) {
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    if (s.size() % 2) fail("bad hex");
    Bytes out(s.size() / 2);
    for (size_t i = 0; i < out.size(); i++) {
        int a = val(s[2 * i]), b = val(s[2 * i + 1]);
        if (a < 0 || b < 0) fail("bad hex");
        out[i] = uint8_t(a << 4 | b);
    }
    return out;
}

Bytes be64(u64 x) {
    Bytes b(8);
    for (int i = 0; i < 8; i++) b[i] = uint8_t(x >> (56 - 8 * i));
    return b;
}

u64 read_be64(const uint8_t* p) {
    u64 x = 0;
    for (int i = 0; i < 8; i++) x = x << 8 | p[i];
    return x;
}

Bytes random_bytes(size_t n) {
    Bytes b(n);
    if (RAND_bytes(b.data(), int(n)) != 1) fail("no randomness");
    return b;
}

// ---- files -------------------------------------------------------------------
bool exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot read " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void write_file(const std::string& path, View data, int mode) {
    std::string tmp = path + ".tmp" + std::to_string(getpid());
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, mode);
    if (fd < 0) fail("cannot write " + path);
    size_t done = 0;
    while (done < data.n) {
        ssize_t k = write(fd, data.p + done, data.n - done);
        if (k <= 0) {
            close(fd);
            unlink(tmp.c_str());
            fail("cannot write " + path);
        }
        done += size_t(k);
    }
    close(fd);
    if (rename(tmp.c_str(), path.c_str()) != 0) fail("cannot write " + path);
}

void make_dirs(const std::string& path) {
    for (size_t i = 1; i <= path.size(); i++) {
        if (i == path.size() || path[i] == '/') mkdir(path.substr(0, i).c_str(), 0755);
    }
}

void remove_all(const std::string& path) {
    struct stat st;
    if (lstat(path.c_str(), &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        if (DIR* d = opendir(path.c_str())) {
            while (dirent* e = readdir(d)) {
                std::string name = e->d_name;
                if (name != "." && name != "..") remove_all(path + "/" + name);
            }
            closedir(d);
        }
        rmdir(path.c_str());
    } else {
        unlink(path.c_str());
    }
}

std::optional<json> read_json(const std::string& path) {
    if (!exists(path)) return std::nullopt;
    json v = json::parse(read_file(path), nullptr, false);
    if (v.is_discarded()) return std::nullopt;
    return v;
}

void write_json(const std::string& path, const json& v) { write_file(path, v.dump()); }

// ---- random numbers ----------------------------------------------------------
u64 Rng::next() {
    s += 0x9E3779B97F4A7C15ULL;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double Rng::unit() { return (double(next() >> 11) + 0.5) / double(1ULL << 53); }

std::vector<float> Rng::normal(size_t n, float std) {
    std::vector<float> out(n);
    for (auto& x : out) {
        double a = unit(), b = unit();
        x = float(std::sqrt(-2.0 * std::log(a)) * std::cos(2.0 * M_PI * b)) * std;
    }
    return out;
}

// ---- hashing -----------------------------------------------------------------
Sha384::Sha384() : ctx_(EVP_MD_CTX_new()) {
    if (!ctx_ || EVP_DigestInit_ex(static_cast<EVP_MD_CTX*>(ctx_), EVP_sha384(), nullptr) != 1) fail("SHA-384 is not available");
}
Sha384::~Sha384() { EVP_MD_CTX_free(static_cast<EVP_MD_CTX*>(ctx_)); }
void Sha384::update(View v) { EVP_DigestUpdate(static_cast<EVP_MD_CTX*>(ctx_), v.p, v.n); }
Hash Sha384::finish() {
    Hash h;
    unsigned int n = 0;
    EVP_DigestFinal_ex(static_cast<EVP_MD_CTX*>(ctx_), h.data(), &n);
    return h;
}

Hash sha384(std::initializer_list<View> parts) {
    Sha384 h;
    for (const View& p : parts) h.update(p);
    return h.finish();
}

Hash hash_from_hex(const std::string& s) {
    Bytes b = unhex(s);
    if (b.size() != 48) fail("not a hash");
    Hash h;
    std::copy(b.begin(), b.end(), h.begin());
    return h;
}

// ---- Merkle tree -------------------------------------------------------------
static Hash leaf(size_t i, View data) {
    Bytes zero{0};
    return sha384({zero, be64(i), data});
}

static std::vector<std::vector<Hash>> levels(const std::vector<Hash>& leaves) {
    std::vector<std::vector<Hash>> lv(1);
    for (size_t i = 0; i < leaves.size(); i++) lv[0].push_back(leaf(i, leaves[i]));
    Bytes one{1};
    while (lv.back().size() > 1) {
        const auto& cur = lv.back();
        std::vector<Hash> next;
        for (size_t i = 0; i < cur.size(); i += 2) {
            next.push_back(i + 1 < cur.size() ? sha384({one, cur[i], cur[i + 1]}) : cur[i]);
        }
        lv.push_back(std::move(next));
    }
    return lv;
}

Hash merkle_root(const std::vector<Hash>& leaves) {
    if (leaves.empty()) fail("no leaves");
    return levels(leaves).back()[0];
}

Proof merkle_proof(const std::vector<Hash>& leaves, size_t index) {
    auto lv = levels(leaves);
    Proof proof;
    size_t i = index;
    for (size_t l = 0; l + 1 < lv.size(); l++) {
        size_t sib = i ^ 1;
        if (sib < lv[l].size()) proof.emplace_back(hex(lv[l][sib]), sib < i);
        i /= 2;
    }
    return proof;
}

bool merkle_verify(const Hash& root, size_t index, View data, const Proof& proof) {
    Hash node = leaf(index, data);
    Bytes one{1};
    for (const auto& [sib_hex, left] : proof) {
        Bytes sib;
        try {
            sib = unhex(sib_hex);
        } catch (const Error&) {
            return false;
        }
        node = left ? sha384({one, sib, node}) : sha384({one, node, sib});
    }
    return node == root;
}

// ---- hybrid keys -------------------------------------------------------------
namespace {
struct PKey {
    EVP_PKEY* k;
    explicit PKey(EVP_PKEY* k_) : k(k_) {}
    ~PKey() { EVP_PKEY_free(k); }
    PKey(const PKey&) = delete;
    PKey& operator=(const PKey&) = delete;
};

Bytes sign_with(EVP_PKEY* key, View msg, size_t want) {
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    Bytes sig(want);
    size_t n = want;
    bool ok = ctx && key && EVP_DigestSignInit(ctx, nullptr, nullptr, nullptr, key) == 1 &&
              EVP_DigestSign(ctx, sig.data(), &n, msg.p, msg.n) == 1 && n == want;
    EVP_MD_CTX_free(ctx);
    if (!ok) fail("signing failed");
    return sig;
}

bool verify_with(EVP_PKEY* key, View msg, View sig) {
    if (!key) return false;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    bool ok = ctx && EVP_DigestVerifyInit(ctx, nullptr, nullptr, nullptr, key) == 1 &&
              EVP_DigestVerify(ctx, sig.p, sig.n, msg.p, msg.n) == 1;
    EVP_MD_CTX_free(ctx);
    return ok;
}

Bytes raw_public(EVP_PKEY* key, size_t want) {
    Bytes out(want);
    size_t n = want;
    if (!key || EVP_PKEY_get_raw_public_key(key, out.data(), &n) != 1 || n != want) fail("cannot read public key");
    return out;
}
}  // namespace

Keys Keys::generate() {
    Keys k;
    k.ed_seed_ = random_bytes(32);
    PKey ed(EVP_PKEY_new_raw_private_key(EVP_PKEY_ED25519, nullptr, k.ed_seed_.data(), 32));
    k.ed_pub_ = raw_public(ed.k, ED_PUB);
    PKey pq(EVP_PKEY_Q_keygen(nullptr, nullptr, "ML-DSA-65"));
    if (!pq.k) fail("this OpenSSL has no ML-DSA-65 (version 3.5 or newer is needed)");
    k.pq_pub_ = raw_public(pq.k, PQ_PUB);
    k.pq_sk_.resize(PQ_SK);
    size_t n = PQ_SK;
    if (EVP_PKEY_get_raw_private_key(pq.k, k.pq_sk_.data(), &n) != 1 || n != PQ_SK) fail("cannot read ML-DSA key");
    return k;
}

Bytes Keys::public_key() const {
    Bytes out = ed_pub_;
    out.insert(out.end(), pq_pub_.begin(), pq_pub_.end());
    return out;
}

std::string Keys::address() const { return osei::address(public_key()); }

Bytes Keys::sign(View msg) const {
    PKey ed(EVP_PKEY_new_raw_private_key(EVP_PKEY_ED25519, nullptr, ed_seed_.data(), 32));
    PKey pq(EVP_PKEY_new_raw_private_key_ex(nullptr, "ML-DSA-65", nullptr, pq_sk_.data(), pq_sk_.size()));
    Bytes out = sign_with(ed.k, msg, ED_SIG);
    Bytes b = sign_with(pq.k, msg, PQ_SIG);
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

void Keys::save(const std::string& path) const {
    Bytes raw = ed_seed_;
    raw.insert(raw.end(), pq_sk_.begin(), pq_sk_.end());
    raw.insert(raw.end(), pq_pub_.begin(), pq_pub_.end());
    write_file(path, raw, 0600);
}

Keys Keys::load(const std::string& path) {
    std::string raw = read_file(path);
    if (raw.size() != 32 + PQ_SK + PQ_PUB) fail(path + " is not an OSEI key file");
    auto part = [&](size_t a, size_t n) { return Bytes(raw.begin() + long(a), raw.begin() + long(a + n)); };
    Keys k;
    k.ed_seed_ = part(0, 32);
    k.pq_sk_ = part(32, PQ_SK);
    k.pq_pub_ = part(32 + PQ_SK, PQ_PUB);
    PKey ed(EVP_PKEY_new_raw_private_key(EVP_PKEY_ED25519, nullptr, k.ed_seed_.data(), 32));
    k.ed_pub_ = raw_public(ed.k, ED_PUB);
    return k;
}

Keys Keys::load_or_create(const std::string& path) {
    if (exists(path)) return load(path);
    Keys k = generate();
    k.save(path);
    return k;
}

std::string address(View public_key) {
    Hash h = sha384({public_key});
    return hex(View(h.data(), 20));
}

bool verify(View pub, View msg, View sig) {
    if (pub.n != ED_PUB + PQ_PUB || sig.n != ED_SIG + PQ_SIG) return false;
    PKey ed(EVP_PKEY_new_raw_public_key(EVP_PKEY_ED25519, nullptr, pub.p, ED_PUB));
    PKey pq(EVP_PKEY_new_raw_public_key_ex(nullptr, "ML-DSA-65", nullptr, pub.p + ED_PUB, PQ_PUB));
    bool ed_ok = verify_with(ed.k, msg, View(sig.p, ED_SIG));
    bool pq_ok = verify_with(pq.k, msg, View(sig.p + ED_SIG, PQ_SIG));
    return ed_ok && pq_ok;
}

// ---- ledger ------------------------------------------------------------------
std::string canon(const json& v) { return v.dump(); }

std::string u128_str(u128 x) {
    if (x == 0) return "0";
    std::string s;
    while (x > 0) {
        s.push_back(char('0' + int(x % 10)));
        x /= 10;
    }
    std::reverse(s.begin(), s.end());
    return s;
}

u128 u128_parse(const std::string& s) {
    if (s.empty() || s.size() > 39) fail("bad number");
    u128 x = 0;
    for (char c : s) {
        if (c < '0' || c > '9') fail("bad number");
        x = x * 10 + u128(c - '0');
    }
    return x;
}

// Share `pool` units by score with largest-remainder rounding. The parts always add up to the pool.
// If every score is zero nobody is paid and the caller carries the pool over.
std::map<std::string, u64> split_pool(u64 pool, const std::map<std::string, u128>& scores) {
    u128 total = 0;
    for (const auto& kv : scores) total += kv.second;
    std::map<std::string, u64> out;
    if (total == 0) {
        for (const auto& kv : scores) out[kv.first] = 0;
        return out;
    }
    std::map<std::string, u128> rem;
    u64 paid = 0;
    for (const auto& [k, s] : scores) {
        if (pool != 0 && s > ~u128(0) / pool) fail("score is too large");
        u128 x = u128(pool) * s;
        out[k] = u64(x / total);
        rem[k] = x % total;
        paid += out[k];
    }
    std::vector<std::string> order;
    for (const auto& kv : scores) order.push_back(kv.first);
    std::sort(order.begin(), order.end(), [&](const std::string& a, const std::string& b) {
        return rem[a] != rem[b] ? rem[a] > rem[b] : a < b;
    });
    u64 left = pool - paid;
    for (size_t i = 0; i < order.size() && i < left; i++) out[order[i]] += 1;
    return out;
}

u64 emission(u64 round, u64 start, u64 halving) {
    u64 n = round / std::max<u64>(halving, 1);
    return n < 64 ? start >> n : 0;
}

json Entry::core() const { return json{{"i", i}, {"prev", prev}, {"type", kind}, {"body", body}, {"signer", signer}}; }

static std::string zero_hash() { return std::string(96, '0'); }

Ledger::Ledger(std::string path) : path_(std::move(path)) { refresh(); }

void Ledger::refresh() {
    struct stat st;
    size_t size = stat(path_.c_str(), &st) == 0 ? size_t(st.st_size) : 0;
    if (size == read_) return;
    if (size < read_) {         // the file was replaced: start again
        entries.clear();
        checked_ = Checked{};
        read_ = 0;
    }
    std::ifstream f(path_, std::ios::binary);
    f.seekg(std::streamoff(read_));
    std::string text(size - read_, '\0');
    f.read(&text[0], std::streamsize(text.size()));
    text.resize(size_t(f.gcount()));
    text.resize(text.rfind('\n') == std::string::npos ? 0 : text.rfind('\n') + 1);     // whole lines only
    read_ += text.size();
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        json j = json::parse(line);
        Entry e;
        e.i = j.at("i").get<u64>();
        e.prev = j.at("prev").get<std::string>();
        e.kind = j.at("type").get<std::string>();
        e.body = j.at("body");
        e.signer = j.at("signer").get<std::string>();
        e.sig = j.at("sig").get<std::string>();
        e.hash = j.at("hash").get<std::string>();
        entries.push_back(std::move(e));
    }
}

std::string Ledger::head() const { return entries.empty() ? zero_hash() : entries.back().hash; }

const Entry& Ledger::append(const std::string& kind, json body, const Keys& keys) {
    Entry e;
    e.i = entries.size();
    e.prev = head();
    e.kind = kind;
    e.body = std::move(body);
    e.signer = hex(keys.public_key());
    std::string core = canon(e.core());
    e.sig = hex(keys.sign(core));
    e.hash = hex(sha384({core, e.sig}));
    ojson line = {{"i", e.i}, {"prev", e.prev}, {"type", e.kind}, {"body", e.body}, {"signer", e.signer}, {"sig", e.sig}, {"hash", e.hash}};
    std::string text = line.dump() + "\n";
    int fd = open(path_.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0 || write(fd, text.data(), text.size()) != ssize_t(text.size())) {
        if (fd >= 0) close(fd);
        fail("cannot write the ledger");
    }
    fsync(fd);
    close(fd);
    read_ += text.size();
    entries.push_back(std::move(e));
    return entries.back();
}

State Ledger::state() const {
    // Start from the checked part if it is still the front of this ledger, else from the beginning.
    Checked c;
    if (checked_.n > 0 && checked_.n <= entries.size() && entries[checked_.n - 1].hash == checked_.prev) c = checked_;
    State& st = c.st;
    std::string& prev = c.prev;
    std::string& validator = c.validator;
    u64 &start = c.start, &halving = c.halving;
    if (c.n == 0) prev = zero_hash();
    for (size_t i = c.n; i < entries.size(); i++) {
        const Entry& e = entries[i];
        std::string at = "entry " + std::to_string(i) + ": ";
        if (e.i != i || e.prev != prev) fail(at + "chain is broken");
        std::string core = canon(e.core());
        Bytes signer, sig;
        try {
            signer = unhex(e.signer);
            sig = unhex(e.sig);
        } catch (const Error&) {
            fail(at + "bad signature");
        }
        if (!verify(signer, core, sig)) fail(at + "bad signature");
        if (hex(sha384({core, e.sig})) != e.hash) fail(at + "bad hash");
        if (validator.empty()) validator = e.signer;
        else if (validator != e.signer) fail(at + "not signed by the validator");
        const json& b = e.body;
        auto num = [&](const char* k) -> u64 {
            if (!b.is_object() || !b.contains(k) || !b[k].is_number_unsigned()) fail(at + k + " must be a whole number");
            return b[k].get<u64>();
        };
        auto text = [&](const char* k) -> std::string {
            if (!b.is_object() || !b.contains(k) || !b[k].is_string()) fail(at + "no " + k);
            return b[k].get<std::string>();
        };
        if (e.kind == "genesis") {
            if (i != 0) fail("genesis must be first");
            const json p = b.value("params", json::object());
            start = p.value("emission", u64(0));
            halving = p.value("halving", u64(1));
        } else if (e.kind == "register") {
            st.stakes[text("address")] += num("stake");
            st.minted += num("stake");
        } else if (e.kind == "slash") {
            u64& s = st.stakes[text("address")];
            u64 amount = std::min(num("amount"), s);
            s -= amount;
            st.burned += amount;
        } else if (e.kind == "payout") {
            u64 round = num("round");
            if (round != st.next_round) fail(at + "round " + std::to_string(round) + " is paid out of order or twice");
            st.next_round += 1;
            u64 pool = emission(round, start, halving) + st.carry;
            if (!b.contains("amounts") || !b["amounts"].is_object()) fail(at + "no amounts");
            u64 paid = 0;
            for (const auto& [addr, v] : b["amounts"].items()) {
                if (!v.is_number_unsigned()) fail(at + "bad amount");
                u64 x = v.get<u64>();
                if (x > pool - std::min(paid, pool)) fail(at + "payout does not match the pool");
                paid += x;
                st.balances[addr] += x;
            }
            if (paid != 0 && paid != pool) fail(at + "payout does not match the pool");
            st.minted += pool - st.carry;
            st.carry = pool - paid;
        }
        prev = e.hash;
    }
    c.n = entries.size();
    u64 held = st.carry;
    for (const auto& kv : st.balances) held += kv.second;
    for (const auto& kv : st.stakes) held += kv.second;
    if (held != st.minted - st.burned) fail("supply does not add up");
    checked_ = c;
    return st;
}

const Entry* Ledger::last(const std::string& kind) const {
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        if (it->kind == kind) return &*it;
    }
    return nullptr;
}

// ---- token data --------------------------------------------------------------
// Fake text with learnable patterns, for tests. Each token depends on the one before.
void synthetic(const std::string& path, u64 vocab, size_t n, u64 seed) {
    Rng rng(seed);
    std::vector<uint16_t> next(vocab * 4);
    for (auto& x : next) x = uint16_t(rng.below(vocab));
    Bytes bytes;
    bytes.reserve(n * 2);
    uint16_t t = 0;
    for (size_t i = 0; i < n; i++) {
        // The order of the two draws matters: it must match on every machine.
        if (rng.below(10) == 0) {
            t = uint16_t(rng.below(vocab));
        } else {
            t = next[size_t(t) * 4 + rng.below(4)];
        }
        bytes.push_back(uint8_t(t & 255));
        bytes.push_back(uint8_t(t >> 8));
    }
    write_file(path, bytes);
}

Corpus::Corpus(const std::string& path, size_t ctx_) : ctx(ctx_) {
    std::string raw = read_file(path);
    tokens_.resize(raw.size() / 2);
    for (size_t i = 0; i < tokens_.size(); i++) tokens_[i] = uint16_t(uint8_t(raw[2 * i]) | uint8_t(raw[2 * i + 1]) << 8);
    size_t n = tokens_.size();
    train_end_ = n * 95 / 100;
    shard_len_ = train_end_ / n_shards;
    if (shard_len_ <= ctx + 1 || n - train_end_ < (n_suites_ + 1) * (ctx + 1)) fail("not enough data for this context size");
}

std::vector<int64_t> Corpus::take(const std::vector<size_t>& starts) const {
    std::vector<int64_t> out;
    out.reserve(starts.size() * (ctx + 1));
    for (size_t s : starts) {
        for (size_t i = 0; i <= ctx; i++) out.push_back(tokens_[s + i]);
    }
    return out;
}

std::vector<int64_t> Corpus::batch(size_t shard, const std::vector<size_t>& replay, u64 seed, u64 step, size_t size) const {
    Rng rng(seed ^ (step * 0xA24BAED4963EE407ULL));
    size_t n_replay = replay.empty() ? 0 : size / 4;    // a quarter of the rows replay older shards
    std::vector<size_t> starts(size);
    for (size_t i = 0; i < size; i++) {
        size_t s = i < size - n_replay ? shard : replay[rng.below(replay.size())];
        starts[i] = s * shard_len_ + rng.below(shard_len_ - ctx - 1);
    }
    return take(starts);
}

Seqs Corpus::held(size_t part, size_t m) const {
    size_t span = (tokens_.size() - train_end_) / (n_suites_ + 1);
    m = std::min(m, span / (ctx + 1));
    size_t start = train_end_ + part * span;
    std::vector<size_t> starts(m);
    for (size_t i = 0; i < m; i++) starts[i] = start + i * (ctx + 1);
    return {m, take(starts)};
}

std::vector<Seqs> Corpus::suites(size_t m) const {
    std::vector<Seqs> out;
    for (size_t k = 0; k < n_suites_; k++) out.push_back(held(1 + k, m));
    return out;
}

}  // namespace osei
