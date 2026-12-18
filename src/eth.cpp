// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// Linking an Ethereum wallet (MetaMask) to an OSEI address.
// The Ethereum wallet signs a short text that names both addresses, and the OSEI key signs
// the same text. Together they prove that one person holds both keys. No transaction is sent.
#define OPENSSL_SUPPRESS_DEPRECATED
#include <memory>

#include <openssl/bn.h>
#include <openssl/ec.h>
#include <openssl/evp.h>
#include <openssl/obj_mac.h>

#include "base.hpp"

namespace osei {
namespace {

struct Free {
    void operator()(BIGNUM* p) const { BN_free(p); }
    void operator()(BN_CTX* p) const { BN_CTX_free(p); }
    void operator()(EC_GROUP* p) const { EC_GROUP_free(p); }
    void operator()(EC_POINT* p) const { EC_POINT_free(p); }
};
template <class T>
using Ptr = std::unique_ptr<T, Free>;

Bytes address_of(const EC_GROUP* g, const EC_POINT* q, BN_CTX* ctx) {
    unsigned char raw[65];
    if (EC_POINT_point2oct(g, q, POINT_CONVERSION_UNCOMPRESSED, raw, sizeof raw, ctx) != 65) fail("bad public key");
    Bytes h = keccak256(View(raw + 1, 64));
    return Bytes(h.end() - 20, h.end());
}

}  // namespace

Bytes keccak256(View data) {
    static EVP_MD* const md = EVP_MD_fetch(nullptr, "KECCAK-256", nullptr);     // fetched once, kept for the whole run
    Bytes out(32);
    unsigned int n = 0;
    if (!md || EVP_Digest(data.p, data.n, out.data(), &n, md, nullptr) != 1 || n != 32) fail("Keccak-256 is not available");
    return out;
}

// What a wallet really signs for a text: a fixed prefix, the length, then the text.
static Bytes eth_text_hash(const std::string& text) {
    std::string framed = std::string("\x19") + "Ethereum Signed Message:\n" + std::to_string(text.size()) + text;
    return keccak256(framed);
}

std::string eth_address_of_key(View secret) {
    Ptr<BN_CTX> ctx(BN_CTX_new());
    Ptr<EC_GROUP> g(EC_GROUP_new_by_curve_name(NID_secp256k1));
    Ptr<BIGNUM> d(BN_bin2bn(secret.p, int(secret.n), nullptr));
    Ptr<EC_POINT> q(EC_POINT_new(g.get()));
    if (!EC_POINT_mul(g.get(), q.get(), d.get(), nullptr, nullptr, ctx.get())) fail("bad key");
    return "0x" + hex(address_of(g.get(), q.get(), ctx.get()));
}

// The address whose key made this 65-byte signature (r, s, v) over the text. Fails if there is none.
std::string eth_recover(const std::string& text, View sig) {
    if (sig.n != 65) fail("a wallet signature has 65 bytes");
    int v = sig.p[64] >= 27 ? sig.p[64] - 27 : sig.p[64];
    if (v != 0 && v != 1) fail("bad signature");
    Ptr<BN_CTX> ctx(BN_CTX_new());
    Ptr<EC_GROUP> g(EC_GROUP_new_by_curve_name(NID_secp256k1));
    const BIGNUM* n = EC_GROUP_get0_order(g.get());
    Bytes hash = eth_text_hash(text);
    Ptr<BIGNUM> r(BN_bin2bn(sig.p, 32, nullptr)), s(BN_bin2bn(sig.p + 32, 32, nullptr)), z(BN_bin2bn(hash.data(), 32, nullptr));
    Ptr<BIGNUM> rinv(BN_new()), u1(BN_new()), u2(BN_new());
    if (BN_is_zero(r.get()) || BN_is_zero(s.get()) || BN_cmp(r.get(), n) >= 0 || BN_cmp(s.get(), n) >= 0) fail("bad signature");
    // The point R has x = r. The signer's key is Q = (s*R - z*G) / r.
    Ptr<EC_POINT> big_r(EC_POINT_new(g.get())), q(EC_POINT_new(g.get()));
    if (!EC_POINT_set_compressed_coordinates(g.get(), big_r.get(), r.get(), v, ctx.get())) fail("bad signature");
    if (!BN_mod_inverse(rinv.get(), r.get(), n, ctx.get()) || !BN_mod_mul(u1.get(), z.get(), rinv.get(), n, ctx.get()) ||
        !BN_mod_sub(u1.get(), n, u1.get(), n, ctx.get()) || !BN_mod_mul(u2.get(), s.get(), rinv.get(), n, ctx.get()) ||
        !EC_POINT_mul(g.get(), q.get(), u1.get(), big_r.get(), u2.get(), ctx.get()) || EC_POINT_is_at_infinity(g.get(), q.get()))
        fail("bad signature");
    return "0x" + hex(address_of(g.get(), q.get(), ctx.get()));
}

bool eth_address_ok(const std::string& a) {
    return a.size() == 42 && a[0] == '0' && a[1] == 'x' && a.find_first_not_of("0123456789abcdef", 2) == std::string::npos;
}

std::string link_message(const std::string& osei_address, const std::string& eth_address) {
    return "OSEI wallet link\nOSEI address: " + osei_address + "\nEthereum address: " + eth_address +
           "\nThis links the two addresses. It sends no transaction and moves no money.";
}

json make_link(const Keys& keys, const std::string& eth_address, View eth_sig) {
    if (!eth_address_ok(eth_address)) fail("that is not an Ethereum address");
    std::string text = link_message(keys.address(), eth_address);
    if (eth_recover(text, eth_sig) != eth_address) fail("the wallet signature does not match that address");
    return {{"type", "osei-link-v1"}, {"osei", keys.address()}, {"ethereum", eth_address}, {"ethereum_sig", hex(eth_sig)},
            {"public", hex(keys.public_key())}, {"sig", hex(keys.sign(text))}};
}

bool check_link(const json& link) {
    try {
        std::string osei = link.at("osei").get<std::string>(), eth = link.at("ethereum").get<std::string>();
        Bytes pub = unhex(link.at("public").get<std::string>());
        std::string text = link_message(osei, eth);
        return link.at("type").get<std::string>() == "osei-link-v1" && eth_address_ok(eth) && address(pub) == osei &&
               verify(pub, text, unhex(link.at("sig").get<std::string>())) && eth_recover(text, unhex(link.at("ethereum_sig").get<std::string>())) == eth;
    } catch (const std::exception&) {
        return false;
    }
}

std::string linked_ethereum(const std::string& home, const std::string& osei_address) {
    auto link = read_json(home + "/wallet-link.json");
    if (!link || !check_link(*link) || link->at("osei").get<std::string>() != osei_address) return "";
    return link->at("ethereum").get<std::string>();
}

}  // namespace osei
