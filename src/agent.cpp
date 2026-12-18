// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// The agent: one prompt for chatting with the model and for running the node.
#include "agent.hpp"

#include <csignal>
#include <deque>
#include <fstream>
#include <iostream>
#include <queue>

#include <unistd.h>

#include "chat.hpp"
#include "engine.hpp"

namespace osei {
namespace {

std::atomic<bool>* g_stop = nullptr;
void on_interrupt(int) {
    if (g_stop) g_stop->store(true);
}

// A whole number typed by the user, with a clear message when it is not one.
u64 number(const std::string& s, const std::string& what) {
    if (s.empty() || s.size() > 12 || s.find_first_not_of("0123456789") != std::string::npos) fail(what + " must be a whole number");
    return std::stoull(s);
}

std::string coins(u64 units) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.4f", double(units) / double(UNIT));
    return buf;
}

class Agent {
  public:
    Agent(const std::string& home, bool yes) : home_(home), yes_(yes), node_(home, torch::kCPU), chat_(home, best_device()) {
        box_.add({"help", "help", "List what the agent can do.", "commands tools usage", false});
        box_.add({"status", "status", "Show the round, model size, experts and loss.", "state progress network info", false});
        box_.add({"wallet", "wallet", "Show your address, coins and stake.", "balance coins money address account earned", false});
        box_.add({"mine", "mine [rounds]", "Train, audit, merge and earn test coins. One round if no number is given.", "train mining start work rounds learn", true});
        box_.add({"verify", "verify", "Replay the ledger and check the model file against it.", "check ledger audit consistent valid", false});
        box_.add({"ask", "ask <text>", "Let the model continue a text. Plain lines do this too.", "say write story continue generate", false});
        box_.add({"more", "more", "Let the model continue its last reply.", "continue further longer next", false});
        box_.add({"receipt", "receipt", "Show the signed receipt of the last reply and check it.", "proof signature signed", false});
        box_.add({"set", "set <tokens|temperature|seed> <value>", "Change how replies are produced.", "setting option length random", false});
        box_.add({"remember", "remember <text>", "Save a note.", "note save store keep", false});
        box_.add({"recall", "recall <words>", "Find saved notes that share words with yours.", "notes search find memory lookup", false});
        box_.add({"quit", "quit", "Leave.", "exit bye leave close", false});
        std::ifstream f(home_ + "/agent/notes.jsonl");
        for (std::string line; std::getline(f, line);) {
            json j = json::parse(line, nullptr, false);
            if (j.is_string()) add_note(j.get<std::string>());
        }
        opt_.max_new = 120;
    }

    // Run one typed line. It may hold several steps separated by ';'. Returns false to leave.
    bool line(const std::string& text) {
        std::deque<std::string> steps;
        for (auto& s : split_plan(text)) steps.push_back(std::move(s));
        while (!steps.empty()) {
            std::string step = std::move(steps.front());
            steps.pop_front();
            try {
                if (!run(step)) return false;
            } catch (const std::exception& e) {
                std::cout << "Error: " << e.what() << "\n";
                if (!steps.empty()) std::cout << "Skipped " << steps.size() << " later step(s).\n";
                failed_ = true;
                break;
            }
        }
        return true;
    }

    bool failed() const { return failed_; }
    std::atomic<bool>* stop_flag() { return node_.stop.get(); }

  private:
    bool confirm(const std::string& question) {
        if (yes_) return true;
        std::cout << question << " [y/N] " << std::flush;
        std::string answer;
        if (!std::getline(std::cin, answer)) return false;
        return !answer.empty() && (answer[0] == 'y' || answer[0] == 'Y');
    }

    bool run(const std::string& step) {
        Call c = box_.resolve(step);
        switch (c.how) {
            case Call::Text: say(c.args); return true;
            case Call::Unknown: std::cout << "No such command. Type /help.\n"; return true;
            case Call::Ambiguous: {
                std::cout << "Did you mean:";
                for (const auto& o : c.options) std::cout << " /" << o;
                std::cout << "\n";
                return true;
            }
            case Call::Guess:
                // A guess is never run without asking. If it is wrong, the line goes to the model.
                if (!confirm("Run /" + c.tool + (c.args.empty() ? "" : " " + c.args) + "?")) {
                    say(step);
                    return true;
                }
                break;
            default: break;
        }
        return call(c.tool, c.args);
    }

    bool call(const std::string& tool, const std::string& args) {
        if (tool == "quit") return false;
        if (tool == "help") {
            for (const Tool& t : box_.tools()) printf("  /%-38s %s\n", t.usage.c_str(), t.help.c_str());
            std::cout << "  Steps can be chained: /mine 2; /verify\n  A line without / goes to the model.\n";
        } else if (tool == "status") {
            node_.reload();
            json s = node_.summary();
            if (!s.value("ready", false)) fail("No network here yet. Run: osei init");
            printf("  round %llu   model %.1fM parameters   experts %zu%s   loss %s\n", (unsigned long long)s["round"].get<u64>(),
                   double(s["params"].get<int64_t>()) / 1e6, s["experts"].get<size_t>(), s["trial"].is_null() ? "" : " (+1 on trial)",
                   s["loss"].is_null() ? "-" : std::to_string(s["loss"].get<double>()).substr(0, 6).c_str());
        } else if (tool == "wallet") {
            node_.reload();
            if (!node_.net) fail("No network here yet. Run: osei init");
            State st = node_.ledger.state();
            u64 total = 0, stake = 0;
            for (size_t w = 0; w < node_.net->workers; w++) {
                std::string a = node_.keys("miner-" + std::to_string(w)).address();
                std::cout << "  miner " << w << "  " << a << "  " << coins(st.balances[a]) << " coins\n";
                total += st.balances[a], stake += st.stakes[a];
            }
            std::cout << "  total " << coins(total) << " test coins (no money value), stake " << coins(stake) << "\n";
            std::string eth = linked_ethereum(home_, node_.keys("miner-0").address());
            if (!eth.empty()) std::cout << "  linked MetaMask wallet " << eth << "\n";
        } else if (tool == "mine") {
            size_t rounds = args.empty() ? 1 : size_t(number(args, "rounds"));
            if (rounds < 1 || rounds > 100000) fail("rounds must be between 1 and 100000");
            node_.reload();
            if (!node_.lock()) fail("a miner is already running on this folder");
            // The folder is held only while mining, so the page can mine when the agent is idle.
            struct Release {
                Node& n;
                ~Release() { n.unlock(); }
            } release{node_};
            node_.device = best_device();
            node_.stop->store(false);
            for (size_t i = 0; i < rounds; i++) {
                auto res = node_.run_round();
                if (!res) {
                    std::cout << "  stopped. The round will pick up where it left off.\n";
                    break;
                }
                u64 paid = 0;
                for (const auto& kv : res->paid) paid += kv.second;
                printf("  round %llu: loss %.4f -> %.4f  %s  paid %s coins\n", (unsigned long long)res->round, res->loss_before,
                       res->loss_after, res->merged ? "merged" : "not merged", coins(paid).c_str());
            }
        } else if (tool == "verify") {
            node_.reload();
            State st = node_.verify();
            std::cout << "  Ledger and model are consistent. Minted " << coins(st.minted) << ", burned " << coins(st.burned) << ".\n";
        } else if (tool == "ask") {
            if (args.empty()) fail("usage: /ask <text>");
            say(args);
        } else if (tool == "more") {
            if (last_reply_.empty()) fail("nothing to continue yet");
            say(last_prompt_ + last_reply_);
        } else if (tool == "receipt") {
            if (receipt_.is_null()) fail("no reply yet");
            std::cout << receipt_["body"].dump(2) << "\n  signature: " << (Chat::matches(receipt_, last_prompt_, last_reply_) ? "valid" : "NOT valid") << "\n";
        } else if (tool == "set") {
            size_t space = args.find(' ');
            std::string what = args.substr(0, space), value = space == std::string::npos ? "" : ToolBox::strip(args.substr(space));
            if (value.empty()) fail("usage: /set <tokens|temperature|seed> <value>");
            if (what == "tokens") {
                opt_.max_new = size_t(number(value, "tokens"));
            } else if (what == "seed") {
                opt_.seed = number(value, "seed");
            } else if (what == "temperature") {
                char* end = nullptr;
                double t = std::strtod(value.c_str(), &end);
                if (end == value.c_str() || *end || !(t >= 0 && t <= 2)) fail("temperature must be a number from 0 to 2");
                opt_.temperature = t;
            } else {
                fail("unknown setting " + what);
            }
            std::cout << "  ok\n";
        } else if (tool == "remember") {
            if (args.empty()) fail("usage: /remember <text>");
            make_dirs(home_ + "/agent");
            std::ofstream(home_ + "/agent/notes.jsonl", std::ios::app) << json(args).dump() << "\n";
            add_note(args);
            std::cout << "  saved (" << notes_.size() << " notes)\n";
        } else if (tool == "recall") {
            auto hits = note_index_.search(args, 3);
            if (hits.empty()) std::cout << "  nothing found\n";
            for (const auto& [score, id] : hits) std::cout << "  - " << notes_[id] << "\n";
        }
        return true;
    }

    void say(const std::string& prompt) {
        std::string why = chat_.problem();
        if (!why.empty()) fail(why);
        if (g_stop) g_stop->store(false);       // an old Ctrl-C must not cut this reply
        Chat::Reply r = chat_.ask(prompt, opt_, [&](const std::string& piece) {
            std::cout << piece << std::flush;
            return !(g_stop && g_stop->load());
        });
        last_prompt_ = prompt, last_reply_ = r.text, receipt_ = r.receipt;
        if (r.stopped) std::cout << "\n  [stopped]\n";
        else if (r.seconds > 0) printf("\n  [%zu tokens, %.0f per second, signed]\n", r.tokens, double(r.tokens) / r.seconds);
        else std::cout << "\n  [from cache, signed]\n";
        if (g_stop) g_stop->store(false);
    }

    void add_note(const std::string& text) {
        notes_.push_back(text);
        note_index_.add(text);
    }

    std::string home_;
    bool yes_, failed_ = false;
    Node node_;
    Chat chat_;
    ToolBox box_;
    GenOptions opt_;
    std::vector<std::string> notes_;
    Bm25 note_index_;
    std::string last_prompt_, last_reply_;
    json receipt_;
};

}  // namespace

int run_agent(const std::string& home, const std::vector<std::string>& commands, bool yes) {
    Agent agent(home, yes);
    g_stop = agent.stop_flag();
    signal(SIGINT, on_interrupt);       // Ctrl-C stops the reply or the round, not the agent
    if (!commands.empty()) {
        for (const auto& c : commands) {
            if (!agent.line(c) || agent.failed()) break;
        }
        return agent.failed() ? 1 : 0;
    }
    bool tty = isatty(0);
    if (tty) {
        std::cout << "OSEI agent. Type /help for commands, or write a text for the model to continue.\n"
                     "The model is small and trained on short stories: it continues text, it does not answer questions.\n";
    }
    for (std::string text;;) {
        if (tty) std::cout << "osei> " << std::flush;
        if (!std::getline(std::cin, text)) {
            if (g_stop && g_stop->exchange(false) && !std::cin.eof()) {     // Ctrl-C at the prompt
                std::cin.clear();
                std::cout << "\n";
                continue;
            }
            break;
        }
        if (!agent.line(text)) break;
    }
    return 0;
}

}  // namespace osei
