// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// A byte-level BPE tokenizer, trained from scratch.
//
// Tokens 0..255 are single bytes, 256 is the end-of-text mark, and every later
// token is a merge of two earlier ones. Any text can be encoded and decoded back exactly.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace osei {

class Tokenizer {
  public:
    static constexpr int END = 256;                    // the end-of-text token
    static constexpr int FIRST_MERGE = 257;

    // Learn merges from a text file until the vocabulary has `vocab` tokens.
    static Tokenizer train(const std::string& text_path, size_t vocab);
    static Tokenizer load(const std::string& path);
    void save(const std::string& path) const;

    std::vector<uint16_t> encode(const std::string& text) const;
    std::string decode(const std::vector<uint16_t>& ids) const;
    // Encode a whole file to u16 little-endian tokens. Returns the token count.
    size_t encode_file(const std::string& text_path, const std::string& out_path) const;
    size_t vocab() const { return FIRST_MERGE + merges_.size(); }

  private:
    void build();
    void encode_word(const std::string& word, std::vector<uint16_t>& out) const;
    std::vector<std::pair<int, int>> merges_;                    // merge i makes token FIRST_MERGE + i
    std::unordered_map<uint64_t, int> rank_;                     // pair -> the token it merges into
    std::vector<std::string> bytes_;                             // token -> the bytes it stands for
    mutable std::unordered_map<std::string, std::vector<uint16_t>> cache_;
};

}  // namespace osei
