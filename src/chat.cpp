// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
#include "chat.hpp"

#include <chrono>

namespace osei {

size_t utf8_whole(const std::string& s) {
    size_t n = s.size();
    // Look back at most 3 bytes for the start of a character that is not finished yet.
    for (size_t back = 1; back <= 3 && back <= n; back++) {
        unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0) == 0x80) continue;                       // a continuation byte: keep looking
        size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return need > back ? n - back : n;
    }
    return n;
}

// Bytes the model produced may not be valid UTF-8. Replace what is not, so the text can go into JSON.
static std::string clean_utf8(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        bool ok = need > 0 && i + need <= s.size();
        for (size_t k = 1; ok && k < need; k++) ok = (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80;
        if (ok && need > 1) {
            // Refuse encodings that are too long for their value, surrogates and values past the last code point.
            unsigned char d = static_cast<unsigned char>(s[i + 1]);
            ok = !(c < 0xC2) && !(c == 0xE0 && d < 0xA0) && !(c == 0xED && d > 0x9F) && !(c == 0xF0 && d < 0x90) && !(c == 0xF4 && d > 0x8F) && c <= 0xF4;
        }
        if (ok) {
            out.append(s, i, need);
            i += need;
        } else {
            out += "\xEF\xBF\xBD";
            i += 1;
        }
    }
    return out;
}

Chat::Chat(std::string home, torch::Device device) : home_(std::move(home)), device_(device) {}

void Chat::refresh() {
    auto net = read_json(home_ + "/net.json");
    if (!net) fail("No network here yet. Run: osei init");
    if (!exists(home_ + "/data/tokenizer.json")) fail("This network was made without text, so it has no tokenizer to chat with.");
    if (!tok_) tok_ = Tokenizer::load(home_ + "/data/tokenizer.json");
    u64 version = net->at("version").get<u64>();
    if (model_ && version == version_) return;
    std::string path = home_ + "/model/v" + std::to_string(version) + ".safetensors";
    if (!exists(path)) {
        // The miner moved on between the two reads. Keep the model already loaded, if there is one.
        if (model_) return;
        fail("the model file is missing");
    }
    model_ = std::make_unique<Model>(Model::load(path, device_));
    model_hash_ = hex(model_->hash());
    version_ = version;
}

std::string Chat::problem() {
    std::lock_guard<std::mutex> lock(mutex_);
    try {
        refresh();
        return "";
    } catch (const std::exception& e) {
        return e.what();
    }
}

void Chat::warm_up() {
    std::lock_guard<std::mutex> lock(mutex_);
    refresh();
    GenOptions opt;
    opt.max_new = 1;
    model_->generate({Tokenizer::END}, opt);       // the first run sets up the GPU; do it before anyone waits
}

Chat::Reply Chat::ask(const std::string& prompt, GenOptions opt, const OnText& on_text) {
    std::lock_guard<std::mutex> lock(mutex_);
    refresh();
    if (prompt.size() > 20000) fail("the message is too long");
    opt.max_new = std::min<size_t>(std::max<size_t>(opt.max_new, 1), size_t(model_->cfg.ctx));
    opt.temperature = std::min(std::max(opt.temperature, 0.0), 2.0);
    opt.top_k = std::min<int64_t>(std::max<int64_t>(opt.top_k, 1), model_->cfg.vocab);
    opt.stop = Tokenizer::END;
    std::string key = model_hash_ + "|" + std::to_string(opt.seed) + "|" + std::to_string(int64_t(opt.temperature * 1000)) + "|" +
                      std::to_string(opt.top_k) + "|" + std::to_string(opt.max_new) + "|" + prompt;
    if (const Reply* hit = cache_.get(key)) {
        Reply r = *hit;
        r.cached = true, r.seconds = 0;
        if (on_text) on_text(r.text);
        return r;
    }
    auto t0 = std::chrono::steady_clock::now();
    // A text starts after an end mark, the same way the training texts do.
    std::vector<int64_t> ids = {Tokenizer::END};
    for (uint16_t id : tok_->encode(prompt)) ids.push_back(id);
    std::string bytes;      // everything produced so far
    size_t sent = 0;        // how much of it has been handed on
    Reply r;
    model_->generate(ids, opt, [&](int64_t token) {
        r.tokens += 1;
        bytes += tok_->decode({uint16_t(token)});
        size_t whole = utf8_whole(bytes);
        if (whole <= sent || !on_text) return true;
        std::string piece = clean_utf8(bytes.substr(sent, whole - sent));
        sent = whole;
        if (!on_text(piece)) r.stopped = true;
        return !r.stopped;
    });
    if (on_text && !r.stopped && sent < bytes.size()) on_text(clean_utf8(bytes.substr(sent)));
    r.text = clean_utf8(bytes);
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // Signed with the wallet key, so a reply carries the same address as the coins.
    Keys k = Keys::load_or_create(home_ + (exists(home_ + "/keys/miner-0.key") ? "/keys/miner-0.key" : "/keys/node.key"));
    json body = {{"type", "osei-reply-v1"}, {"model", model_hash_}, {"version", version_}, {"prompt", hex(sha384({prompt}))}, {"reply", hex(sha384({r.text}))},
                 {"seed", opt.seed}, {"temperature_milli", int64_t(opt.temperature * 1000)}, {"top_k", opt.top_k},
                 {"max_new", opt.max_new}, {"device", device_.is_cuda() ? "gpu" : "cpu"}, {"signer", k.address()}};
    r.receipt = {{"body", body}, {"public", hex(k.public_key())}, {"sig", hex(k.sign(canon(body)))}};
    if (!r.stopped) cache_.put(key, r);     // a reply that was cut short is not the answer to this prompt
    return r;
}

bool Chat::check_receipt(const json& receipt) {
    try {
        const json& body = receipt.at("body");
        Bytes pub = unhex(receipt.at("public").get<std::string>());
        return body.at("type") == "osei-reply-v1" && body.at("signer") == address(pub) && verify(pub, canon(body), unhex(receipt.at("sig").get<std::string>()));
    } catch (const std::exception&) {
        return false;
    }
}

bool Chat::matches(const json& receipt, const std::string& prompt, const std::string& reply) {
    if (!check_receipt(receipt)) return false;
    return receipt["body"].value("prompt", "") == hex(sha384({prompt})) && receipt["body"].value("reply", "") == hex(sha384({reply}));
}

}  // namespace osei
