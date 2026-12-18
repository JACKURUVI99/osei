// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// OSEI: the parts that need no tensor library.
// Random numbers, hashing, Merkle trees, hybrid post-quantum keys, the ledger and files.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace osei {

using json = nlohmann::json;            // keys are kept sorted
using ojson = nlohmann::ordered_json;   // keys keep the order they were added in
using Bytes = std::vector<uint8_t>;
using Hash = std::array<uint8_t, 48>;
using u64 = uint64_t;
using u128 = unsigned __int128;

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};
[[noreturn]] void fail(const std::string& msg);

// A read-only run of bytes. Built from anything that holds bytes.
struct View {
    const uint8_t* p;
    size_t n;
    View(const uint8_t* p_, size_t n_) : p(p_), n(n_) {}
    View(const Bytes& b) : p(b.data()), n(b.size()) {}
    View(const Hash& h) : p(h.data()), n(h.size()) {}
    View(const std::string& s) : p(reinterpret_cast<const uint8_t*>(s.data())), n(s.size()) {}
};

std::string hex(View v);
Bytes unhex(const std::string& s);          // throws on bad input
Bytes be64(u64 x);                          // 8 bytes, big-endian
u64 read_be64(const uint8_t* p);
Bytes random_bytes(size_t n);

// ---- files -----------------------------------------------------------------
bool exists(const std::string& path);
std::string read_file(const std::string& path);                      // throws if missing
void write_file(const std::string& path, View data, int mode = 0644); // atomic: temp file, then rename
void make_dirs(const std::string& path);
void remove_all(const std::string& path);
std::optional<json> read_json(const std::string& path);
void write_json(const std::string& path, const json& v);

// ---- random numbers --------------------------------------------------------
// SplitMix64. Gives the same numbers on every machine.
struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed) {}
    u64 next();
    u64 below(u64 n) { return next() % n; }
    double unit();
    std::vector<float> normal(size_t n, float std);
};

// ---- hashing ---------------------------------------------------------------
class Sha384 {
  public:
    Sha384();
    ~Sha384();
    Sha384(const Sha384&) = delete;
    Sha384& operator=(const Sha384&) = delete;
    void update(View v);
    Hash finish();

  private:
    void* ctx_;
};
Hash sha384(std::initializer_list<View> parts);
Hash hash_from_hex(const std::string& s);

// ---- Merkle tree -----------------------------------------------------------
// leaf = H(0x00, index, data), node = H(0x01, left, right). An odd node moves up unchanged.
using Proof = std::vector<std::pair<std::string, bool>>;   // (sibling hash in hex, sibling is on the left)
Hash merkle_root(const std::vector<Hash>& leaves);
Proof merkle_proof(const std::vector<Hash>& leaves, size_t index);
bool merkle_verify(const Hash& root, size_t index, View data, const Proof& proof);

// ---- hybrid keys -----------------------------------------------------------
// A signature is Ed25519 plus ML-DSA-65 (NIST FIPS 204). Both must be valid,
// so breaking one of the two is not enough to forge.
constexpr size_t ED_SIG = 64, ED_PUB = 32, PQ_SIG = 3309, PQ_PUB = 1952, PQ_SK = 4032;

class Keys {
  public:
    static Keys generate();
    static Keys load(const std::string& path);
    static Keys load_or_create(const std::string& path);
    Bytes public_key() const;
    std::string address() const;
    Bytes sign(View msg) const;
    void save(const std::string& path) const;   // only the owner may read the file

  private:
    Bytes ed_seed_, pq_sk_, pq_pub_, ed_pub_;
};
std::string address(View public_key);
bool verify(View public_key, View msg, View sig);   // true only if both signatures are valid

// ---- ledger ----------------------------------------------------------------
// A hash-chained, signed list of entries. Balances are never stored: they are
// replayed from the entries. All amounts are whole units. No fractions.
constexpr u64 UNIT = 100'000'000;   // units in one coin

std::string canon(const json& v);   // sorted keys, no spaces: the same data always gives the same bytes
std::string u128_str(u128 x);
u128 u128_parse(const std::string& s);
std::map<std::string, u64> split_pool(u64 pool, const std::map<std::string, u128>& scores);
u64 emission(u64 round, u64 start, u64 halving);

struct Entry {
    u64 i = 0;
    std::string prev, kind;
    json body;
    std::string signer, sig, hash;
    json core() const;
};

struct State {
    std::map<std::string, u64> balances, stakes;
    u64 carry = 0, minted = 0, burned = 0, next_round = 0;
};

class Ledger {
  public:
    explicit Ledger(std::string path);
    void refresh();                                 // pick up entries that another process appended
    std::string head() const;
    const Entry& append(const std::string& kind, json body, const Keys& keys);
    State state() const;                            // throws if the chain, a signature or a rule is broken
    const Entry* last(const std::string& kind) const;
    std::vector<Entry> entries;

  private:
    // Entries already checked. A replay continues from here, so its cost is the new entries only.
    struct Checked {
        size_t n = 0;
        State st;
        std::string prev, validator;
        u64 start = 0, halving = 1;
    };
    std::string path_;
    size_t read_ = 0;                               // bytes of the file already read
    mutable Checked checked_;
};

// ---- token data ------------------------------------------------------------
// Text becomes one flat file of token numbers (u16, little-endian). The last
// part is held back for tests and never trained on. The rest is cut into shards.
void synthetic(const std::string& path, u64 vocab, size_t n, u64 seed);

using Seqs = std::pair<size_t, std::vector<int64_t>>;   // (rows, tokens), each row ctx+1 long

class Corpus {
  public:
    Corpus(const std::string& path, size_t ctx);
    // A training batch. It depends only on its inputs, so anyone can rebuild it.
    std::vector<int64_t> batch(size_t shard, const std::vector<size_t>& replay, u64 seed, u64 step, size_t size) const;
    Seqs gate_set(size_t m) const { return held(0, m); }
    std::vector<Seqs> suites(size_t m) const;
    size_t ctx, n_shards = 16;

  private:
    Seqs held(size_t part, size_t m) const;
    std::vector<int64_t> take(const std::vector<size_t>& starts) const;
    std::vector<uint16_t> tokens_;
    size_t train_end_, shard_len_, n_suites_ = 3;
};

// ---- link to an Ethereum wallet such as MetaMask (eth.cpp) ----
Bytes keccak256(View data);
std::string eth_address_of_key(View secret);                           // "0x" + 40 hex digits
std::string eth_recover(const std::string& text, View sig);            // who signed this text
bool eth_address_ok(const std::string& address);
std::string link_message(const std::string& osei_address, const std::string& eth_address);
json make_link(const Keys& keys, const std::string& eth_address, View eth_sig);    // fails unless the wallet signed
bool check_link(const json& link);                                     // both signatures are valid
std::string linked_ethereum(const std::string& home, const std::string& osei_address);   // "" if none

}  // namespace osei
