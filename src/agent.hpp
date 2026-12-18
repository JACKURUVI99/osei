// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// The agent's tool box: which tools exist, and which one a typed line means.
// No model is involved in choosing a tool. The choice is by exact name, by unique
// prefix, or by text search over the tools' descriptions, and a guess always asks first.
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

#include "ds.hpp"

namespace osei {

struct Tool {
    std::string name;       // typed as /name
    std::string usage;      // shown in help, e.g. "mine [rounds]"
    std::string help;       // one line
    std::string hints;      // extra words people use when they mean this tool
    bool changes = false;   // true if it changes the network's state
};

struct Call {
    enum How { Exact, Prefix, Guess, Ambiguous, Unknown, Text };
    How how = Text;
    std::string tool;                       // empty for Ambiguous, Unknown and Text
    std::string args;                       // the rest of the line
    std::vector<std::string> options;       // for Ambiguous: the tools the prefix could mean
};

class ToolBox {
  public:
    void add(const Tool& t) {
        by_name_[t.name] = tools_.size();
        names_.insert(t.name);
        search_.add(t.name + " " + t.help + " " + t.hints);
        tools_.push_back(t);
    }

    const std::vector<Tool>& tools() const { return tools_; }
    const Tool* find(const std::string& name) const {
        auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &tools_[it->second];
    }

    // What a typed line means.
    Call resolve(const std::string& line) const {
        Call c;
        std::string text = strip(line);
        if (text.empty()) return c;
        if (text[0] == '/') {
            size_t space = text.find_first_of(" \t");
            std::string word = text.substr(1, space == std::string::npos ? std::string::npos : space - 1);
            c.args = space == std::string::npos ? "" : strip(text.substr(space));
            if (find(word)) {
                c.how = Call::Exact, c.tool = word;
                return c;
            }
            std::vector<std::string> fits = word.empty() ? std::vector<std::string>{} : names_.complete(word);
            if (fits.size() == 1) c.how = Call::Prefix, c.tool = fits[0];
            else if (fits.size() > 1) c.how = Call::Ambiguous, c.options = fits;
            else c.how = Call::Unknown;
            return c;
        }
        // Plain words. Only a short line that clearly points at one tool is taken as a request for it.
        c.args = text;
        std::vector<std::string> words = words_of(text);
        if (words.size() > 8) return c;
        // Words that say nothing about which tool is meant are left out of the search.
        static const char* const filler[] = {"a", "an", "the", "i", "me", "my", "you", "do", "does", "did", "is", "are", "to", "of", "it", "this",
                                             "that", "how", "what", "many", "much", "have", "has", "can", "could", "please", "now", "and", "for"};
        std::string query;
        for (const auto& w : words) {
            if (std::find_if(std::begin(filler), std::end(filler), [&](const char* f) { return w == f; }) == std::end(filler)) query += w + " ";
        }
        auto best = search_.search(query, 2);
        if (best.empty() || best[0].first < 1.0) return c;
        if (best.size() > 1 && best[0].first < 1.3 * best[1].first) return c;
        c.how = Call::Guess;
        c.tool = tools_[best[0].second].name;
        c.args.clear();
        for (const auto& w : words) {       // a number in the line becomes the argument
            if (w.find_first_not_of("0123456789") == std::string::npos && w.size() <= 6) c.args = w;
        }
        return c;
    }

    static std::string strip(const std::string& s) {
        size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
        return a == std::string::npos ? "" : s.substr(a, b - a + 1);
    }

  private:
    std::vector<Tool> tools_;
    std::unordered_map<std::string, size_t> by_name_;
    Trie names_;
    Bm25 search_;
};

// "mine 2; verify" -> {"mine 2", "verify"}. Steps run in order and stop at the first failure.
inline std::vector<std::string> split_plan(const std::string& line) {
    std::vector<std::string> steps;
    size_t from = 0;
    while (from <= line.size()) {
        size_t at = line.find(';', from);
        std::string step = ToolBox::strip(line.substr(from, at == std::string::npos ? std::string::npos : at - from));
        if (!step.empty()) steps.push_back(step);
        if (at == std::string::npos) break;
        from = at + 1;
    }
    return steps;
}

int run_agent(const std::string& home, const std::vector<std::string>& commands, bool yes);
int run_app(const std::string& home, uint16_t port);

}  // namespace osei
