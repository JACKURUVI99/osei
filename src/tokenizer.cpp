// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
#include "tokenizer.hpp"

#include <algorithm>
#include <queue>

#include "base.hpp"

namespace osei {
namespace {

const std::string END_MARKS[] = {"<|endoftext|>", "<|end|>"};

uint64_t key(int a, int b) { return uint64_t(uint32_t(a)) << 32 | uint32_t(b); }

int byte_class(unsigned char c) {
    if (std::isalpha(c) || c >= 0x80) return 0;   // letters, and bytes of non-ASCII characters
    if (std::isdigit(c)) return 1;
    if (c == ' ') return 2;
    return 3;                                     // punctuation and other white space
}

// Cut text into words. A word is a run of letters or of digits, with one leading
// space attached. Everything else is a word of one byte. Merges never cross words,
// which keeps training fast and tokens tidy.
template <class F>
void split_words(const std::string& s, size_t from, size_t to, F&& emit) {
    size_t i = from;
    while (i < to) {
        size_t start = i;
        if (s[i] == ' ' && i + 1 < to && byte_class(s[i + 1]) <= 1) i++;
        int cls = byte_class(s[i]);
        i++;
        if (cls <= 1) {
            size_t limit = cls == 1 ? start + 4 : to;          // long numbers are cut into short pieces
            while (i < to && i < limit && byte_class(s[i]) == cls) i++;
        }
        emit(start, i - start);
    }
}

// Calls emit_text(from, to) for plain stretches and emit_end() for each end-of-text mark.
// One pass: every mark starts with "<|", so only those places are checked.
template <class T, class E>
void split_marks(const std::string& s, T&& emit_text, E&& emit_end) {
    size_t pos = 0, scan = 0;
    while (true) {
        size_t at = s.find("<|", scan);
        if (at == std::string::npos) break;
        size_t len = 0;
        for (const auto& m : END_MARKS) {
            if (s.compare(at, m.size(), m) == 0) len = m.size();
        }
        if (len == 0) {
            scan = at + 2;
            continue;
        }
        if (at > pos) emit_text(pos, at);
        emit_end();
        pos = scan = at + len;
    }
    if (pos < s.size()) emit_text(pos, s.size());
}

}  // namespace

// Training.
//
// The naive method recounts every pair after every merge. This one keeps
//   - a count for every pair,
//   - for every pair, the list of words it occurs in,
//   - a max-heap of (count, pair), with stale entries skipped when popped.
// A merge then only touches the words that hold the merged pair.
Tokenizer Tokenizer::train(const std::string& text_path, size_t vocab) {
    if (vocab < size_t(FIRST_MERGE) || vocab > 65536) fail("vocabulary must be between 257 and 65536");
    std::string text = read_file(text_path);
    std::unordered_map<std::string, uint64_t> word_count;
    split_marks(text,
        [&](size_t a, size_t b) { split_words(text, a, b, [&](size_t at, size_t n) { word_count[text.substr(at, n)] += 1; }); },
        [] {});
    text.clear();
    text.shrink_to_fit();

    struct Word {
        std::vector<int> syms;
        uint64_t count;
    };
    std::vector<Word> words;
    words.reserve(word_count.size());
    for (const auto& [w, c] : word_count) {
        if (w.size() < 2) continue;
        Word x{{}, c};
        for (unsigned char ch : w) x.syms.push_back(ch);
        words.push_back(std::move(x));
    }
    // A fixed order, so training gives the same tokenizer on every machine.
    std::sort(words.begin(), words.end(), [](const Word& a, const Word& b) { return a.syms < b.syms; });

    std::unordered_map<uint64_t, int64_t> count;
    std::unordered_map<uint64_t, std::vector<uint32_t>> where;
    for (uint32_t w = 0; w < words.size(); w++) {
        const auto& s = words[w].syms;
        for (size_t i = 0; i + 1 < s.size(); i++) {
            uint64_t k = key(s[i], s[i + 1]);
            count[k] += int64_t(words[w].count);
            where[k].push_back(w);
        }
    }
    using Item = std::pair<int64_t, uint64_t>;
    // Highest count first. On a tie the smaller pair wins, so the result is fixed.
    auto less = [](const Item& a, const Item& b) { return a.first != b.first ? a.first < b.first : a.second > b.second; };
    std::priority_queue<Item, std::vector<Item>, decltype(less)> heap(less);
    for (const auto& [k, c] : count) heap.push({c, k});

    Tokenizer tok;
    while (tok.vocab() < vocab && !heap.empty()) {
        auto [c, k] = heap.top();
        heap.pop();
        auto it = count.find(k);
        if (it == count.end() || it->second != c || c <= 0) continue;     // stale entry
        int a = int(k >> 32), b = int(k & 0xffffffff), made = int(tok.vocab());
        tok.merges_.push_back({a, b});
        std::vector<uint32_t> hit = std::move(where[k]);
        where.erase(k);
        std::sort(hit.begin(), hit.end());
        hit.erase(std::unique(hit.begin(), hit.end()), hit.end());
        std::vector<uint64_t> touched;
        for (uint32_t w : hit) {
            auto& s = words[w].syms;
            int64_t n = int64_t(words[w].count);
            for (size_t i = 0; i + 1 < s.size(); i++) {
                uint64_t p = key(s[i], s[i + 1]);
                count[p] -= n;
                touched.push_back(p);
            }
            size_t out = 0;
            for (size_t i = 0; i < s.size(); i++) {
                if (i + 1 < s.size() && s[i] == a && s[i + 1] == b) {
                    s[out++] = made;
                    i++;
                } else {
                    s[out++] = s[i];
                }
            }
            s.resize(out);
            for (size_t i = 0; i + 1 < s.size(); i++) {
                uint64_t p = key(s[i], s[i + 1]);
                count[p] += n;
                touched.push_back(p);
                if (s[i] == made || s[i + 1] == made) where[p].push_back(w);
            }
        }
        count.erase(k);
        std::sort(touched.begin(), touched.end());
        touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
        for (uint64_t p : touched) {
            auto f = count.find(p);
            if (f != count.end() && f->second > 0) heap.push({f->second, p});
        }
    }
    tok.build();
    return tok;
}

void Tokenizer::build() {
    bytes_.assign(FIRST_MERGE, "");
    for (int i = 0; i < 256; i++) bytes_[size_t(i)] = std::string(1, char(i));
    rank_.clear();
    for (size_t i = 0; i < merges_.size(); i++) {
        auto [a, b] = merges_[i];
        if (a < 0 || b < 0 || size_t(a) >= bytes_.size() || size_t(b) >= bytes_.size() || a == END || b == END) fail("bad tokenizer file");
        rank_[key(a, b)] = int(FIRST_MERGE + i);
        bytes_.push_back(bytes_[size_t(a)] + bytes_[size_t(b)]);
    }
}

void Tokenizer::save(const std::string& path) const {
    json merges = json::array();
    for (auto [a, b] : merges_) merges.push_back({a, b});
    write_file(path, json{{"type", "osei-bpe"}, {"version", 1}, {"end", END}, {"merges", merges}}.dump());
}

Tokenizer Tokenizer::load(const std::string& path) {
    json j = json::parse(read_file(path), nullptr, false);
    if (j.is_discarded() || j.value("type", "") != "osei-bpe") fail(path + " is not an OSEI tokenizer");
    Tokenizer tok;
    for (const auto& m : j.at("merges")) tok.merges_.push_back({m.at(0).get<int>(), m.at(1).get<int>()});
    if (tok.vocab() > 65536) fail("bad tokenizer file");
    tok.build();
    return tok;
}

// Apply merges to one word, always the earliest-learned merge first.
// Later merges have higher token numbers, so "earliest" is "lowest number".
void Tokenizer::encode_word(const std::string& word, std::vector<uint16_t>& out) const {
    auto hit = cache_.find(word);
    if (hit != cache_.end()) {
        out.insert(out.end(), hit->second.begin(), hit->second.end());
        return;
    }
    std::vector<int> s;
    for (unsigned char c : word) s.push_back(c);
    while (s.size() > 1) {
        int best = -1;
        for (size_t i = 0; i + 1 < s.size(); i++) {
            auto r = rank_.find(key(s[i], s[i + 1]));
            if (r != rank_.end() && (best < 0 || r->second < best)) best = r->second;
        }
        if (best < 0) break;
        auto [a, b] = merges_[size_t(best - FIRST_MERGE)];
        size_t n = 0;
        for (size_t i = 0; i < s.size(); i++) {
            if (i + 1 < s.size() && s[i] == a && s[i + 1] == b) {
                s[n++] = best;
                i++;
            } else {
                s[n++] = s[i];
            }
        }
        s.resize(n);
    }
    std::vector<uint16_t> ids(s.begin(), s.end());
    out.insert(out.end(), ids.begin(), ids.end());
    if (cache_.size() < 500'000) cache_.emplace(word, std::move(ids));
}

std::vector<uint16_t> Tokenizer::encode(const std::string& text) const {
    std::vector<uint16_t> out;
    split_marks(text,
        [&](size_t a, size_t b) { split_words(text, a, b, [&](size_t at, size_t n) { encode_word(text.substr(at, n), out); }); },
        [&] { out.push_back(uint16_t(END)); });
    return out;
}

std::string Tokenizer::decode(const std::vector<uint16_t>& ids) const {
    std::string out;
    for (uint16_t id : ids) {
        if (id < bytes_.size()) out += bytes_[id];     // the end mark decodes to nothing
    }
    return out;
}

size_t Tokenizer::encode_file(const std::string& text_path, const std::string& out_path) const {
    std::vector<uint16_t> ids = encode(read_file(text_path));
    Bytes raw(ids.size() * 2);
    for (size_t i = 0; i < ids.size(); i++) {
        raw[2 * i] = uint8_t(ids[i] & 255);
        raw[2 * i + 1] = uint8_t(ids[i] >> 8);
    }
    write_file(out_path, raw);
    return ids.size();
}

}  // namespace osei
