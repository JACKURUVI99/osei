// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// Small data structures used by the tokenizer, the chat and the agent.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <list>
#include <memory>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace osei {

// Prefix tree over words. Finds every stored word that starts with a prefix in
// time proportional to the prefix, not to the number of words.
class Trie {
  public:
    void insert(const std::string& word) {
        Node* n = &root_;
        for (unsigned char c : word) {
            auto& next = n->next[c];
            if (!next) next = std::make_unique<Node>();
            n = next.get();
        }
        n->end = true;
    }

    // All stored words that start with `prefix`, in alphabetical order.
    std::vector<std::string> complete(const std::string& prefix) const {
        const Node* n = &root_;
        for (unsigned char c : prefix) {
            auto it = n->next.find(c);
            if (it == n->next.end()) return {};
            n = it->second.get();
        }
        std::vector<std::string> out;
        std::string word = prefix;
        collect(n, word, out);
        std::sort(out.begin(), out.end());
        return out;
    }

  private:
    struct Node {
        std::unordered_map<unsigned char, std::unique_ptr<Node>> next;
        bool end = false;
    };
    static void collect(const Node* n, std::string& word, std::vector<std::string>& out) {
        if (n->end) out.push_back(word);
        for (const auto& [c, child] : n->next) {
            word.push_back(char(c));
            collect(child.get(), word, out);
            word.pop_back();
        }
    }
    Node root_;
};

// Keeps the most recently used entries. Lookup, insert and eviction are all O(1):
// a list holds the order, a hash map points into the list.
template <class K, class V>
class LruCache {
  public:
    explicit LruCache(size_t capacity) : cap_(capacity) {}

    const V* get(const K& key) {
        auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        order_.splice(order_.begin(), order_, it->second);   // move to the front
        return &it->second->second;
    }

    void put(const K& key, V value) {
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->second = std::move(value);
            order_.splice(order_.begin(), order_, it->second);
            return;
        }
        order_.emplace_front(key, std::move(value));
        map_[key] = order_.begin();
        if (map_.size() > cap_) {
            map_.erase(order_.back().first);
            order_.pop_back();
        }
    }

    size_t size() const { return map_.size(); }

  private:
    size_t cap_;
    std::list<std::pair<K, V>> order_;
    std::unordered_map<K, typename std::list<std::pair<K, V>>::iterator> map_;
};

// Lower-case words of a text. Everything that is not a letter or digit splits words.
inline std::vector<std::string> words_of(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            cur.push_back(char(std::tolower(c)));
        } else if (!cur.empty()) {
            out.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
}

// Text search with BM25 ranking over an inverted index (word -> documents that hold it).
// A query only touches the documents that share a word with it.
class Bm25 {
  public:
    // Returns the new document's id.
    size_t add(const std::string& text) {
        size_t id = lengths_.size();
        std::unordered_map<std::string, uint32_t> tf;
        auto words = words_of(text);
        for (const auto& w : words) tf[w] += 1;
        for (const auto& [w, n] : tf) index_[w].push_back({uint32_t(id), n});
        lengths_.push_back(uint32_t(words.size()));
        total_len_ += words.size();
        return id;
    }

    size_t size() const { return lengths_.size(); }

    // The best `k` documents as (score, id), best first. A size-k min-heap keeps this O(n log k).
    std::vector<std::pair<double, size_t>> search(const std::string& query, size_t k) const {
        std::unordered_map<size_t, double> score;
        if (lengths_.empty() || k == 0) return {};
        double n = double(lengths_.size()), avg = double(total_len_) / n;
        auto q = words_of(query);
        std::sort(q.begin(), q.end());
        q.erase(std::unique(q.begin(), q.end()), q.end());
        for (const auto& w : q) {
            auto it = index_.find(w);
            if (it == index_.end()) continue;
            double df = double(it->second.size());
            double idf = std::log(1.0 + (n - df + 0.5) / (df + 0.5));
            for (const Posting& p : it->second) {
                double tf = double(p.count), len = double(lengths_[p.doc]);
                score[p.doc] += idf * tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * len / std::max(avg, 1e-9)));
            }
        }
        using Item = std::pair<double, size_t>;
        auto worse = [](const Item& a, const Item& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
        std::priority_queue<Item, std::vector<Item>, decltype(worse)> heap(worse);   // worst kept item on top
        for (const auto& [doc, s] : score) {
            heap.push({s, doc});
            if (heap.size() > k) heap.pop();
        }
        std::vector<Item> out;
        while (!heap.empty()) {
            out.push_back(heap.top());
            heap.pop();
        }
        std::reverse(out.begin(), out.end());
        return out;
    }

  private:
    struct Posting {
        uint32_t doc, count;
    };
    static constexpr double K1 = 1.2, B = 0.75;
    std::unordered_map<std::string, std::vector<Posting>> index_;
    std::vector<uint32_t> lengths_;
    size_t total_len_ = 0;
};

}  // namespace osei
