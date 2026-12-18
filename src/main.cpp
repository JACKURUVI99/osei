// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// Command line: osei <command>.
#include <csignal>
#include <iostream>

#include <sys/wait.h>
#include <unistd.h>

#include "agent.hpp"
#include "chat.hpp"
#include "engine.hpp"
#include "tokenizer.hpp"

using namespace osei;

namespace {

const char* const SAMPLE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt";
const char* const HELP = R"(OSEI V0 engine

Usage: osei [--home DIR] <command> [options]

  init     create a local network
             --preset full|small|micro|tiny   model size (default small)
             --workers N                miners on this computer (default 2)
             --text FILE                train on your own text file
             --synthetic N              use N made-up tokens instead of text
             --intervals N --steps N --batch N --lr-micro N --gate N
  mine     train, audit, merge and earn test coins
             --rounds N                 stop after N rounds (default: run until stopped)
             --grow                     add a trial expert now
  app      open the page with the chat and the Start mining button (--port N, default 8757)
  chat     let the model continue a text:  osei chat "Once upon a time"
             --tokens N --temperature T --seed N   --receipt FILE (save the signed receipt)
  agent    one prompt for chatting and for running the node
             -c "mine 2; verify"        run these steps and leave
             --yes                      do not ask before running a guessed command
  receipt  check a saved receipt:  osei receipt FILE
  verify   replay the ledger and check the model
  status   show the current state
  bench    measure speed and repeatability (--preset full, --steps 12)

The network folder defaults to ~/.osei (or $OSEI_HOME).)";

std::atomic<bool>* g_stop = nullptr;
void on_signal(int) {
    if (g_stop) g_stop->store(true);
}

// Command-line options. Each one is removed when read, so what is left over is a mistake.
struct Args {
    std::vector<std::string> v;
    bool flag(const std::string& name) {
        auto it = std::find(v.begin(), v.end(), name);
        if (it == v.end()) return false;
        v.erase(it);
        return true;
    }
    std::optional<std::string> value(const std::string& name) {
        auto it = std::find(v.begin(), v.end(), name);
        if (it == v.end()) return std::nullopt;
        if (it + 1 == v.end()) fail(name + " needs a value");
        std::string out = *(it + 1);
        v.erase(it, it + 2);
        return out;
    }
    template <class T>
    std::optional<T> number(const std::string& name) {
        auto s = value(name);
        if (!s) return std::nullopt;
        try {
            size_t used = 0;
            double x = std::stod(*s, &used);
            if (used != s->size() || x < 0 || (T(x) != x && !std::is_floating_point<T>::value)) throw 0;
            return T(x);
        } catch (...) {
            fail(name + " needs a number");
        }
    }
};

// Run a program and wait for it. No shell is involved.
bool run(const std::vector<std::string>& cmd) {
    pid_t pid = fork();
    if (pid == 0) {
        std::vector<char*> argv;
        for (const auto& s : cmd) argv.push_back(const_cast<char*>(s.c_str()));
        argv.push_back(nullptr);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    int st = 0;
    return pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

double coins(u64 units) { return double(units) / double(UNIT); }

void init(const std::string& home, Args& a) {
    if (Node(home, torch::kCPU).net) fail(home + " already holds a network. Pick another folder with --home, or delete it first.");
    std::string preset = a.value("--preset").value_or("small");
    auto cfg = ModelConfig::preset(preset);
    if (!cfg) fail("unknown preset " + preset);
    size_t workers = a.number<size_t>("--workers").value_or(2);
    if (workers < 1 || workers > 64) fail("--workers must be between 1 and 64");
    Params params;
    params.intervals = a.number<size_t>("--intervals").value_or(params.intervals);
    params.steps = a.number<size_t>("--steps").value_or(params.steps);
    params.batch = a.number<size_t>("--batch").value_or(params.batch);
    params.lr_micro = a.number<u64>("--lr-micro").value_or(params.lr_micro);
    params.gate_m = a.number<size_t>("--gate").value_or(params.gate_m);
    if (params.intervals < 1 || params.steps < 1 || params.batch < 1 || params.lr_micro < 1 || params.gate_m < 2) fail("bad training settings");
    auto synthetic_n = a.number<size_t>("--synthetic");
    auto text = a.value("--text");
    make_dirs(home + "/data");
    std::string tokens = home + "/data/tokens.bin";
    if (synthetic_n) {
        synthetic(tokens, u64(cfg->vocab), *synthetic_n, 0);
    } else {
        if (!text) {
            text = home + "/data/sample.txt";
            if (!exists(*text)) {
                std::cout << "Downloading a small open text sample (TinyStories, about 20 MB)..." << std::endl;
                if (!run({"curl", "-fL", "--proto", "=https", "-o", *text + ".part", SAMPLE})) fail("download failed. Use --text FILE to train on your own text.");
                if (rename((*text + ".part").c_str(), text->c_str()) != 0) fail("cannot save the sample");
            }
        }
        std::cout << "Training the tokenizer..." << std::endl;
        Tokenizer tok = Tokenizer::train(*text, size_t(cfg->vocab));
        tok.save(home + "/data/tokenizer.json");
        std::cout << "Encoding the text..." << std::endl;
        std::cout << "  " << tok.encode_file(*text, tokens) << " tokens" << std::endl;
    }
    Node(home, torch::kCPU).init(*cfg, workers, 0, params);
    std::cout << "Ready. Network folder: " << home << std::endl;
}

void mine(const std::string& home, Args& a) {
    u64 rounds = a.number<u64>("--rounds").value_or(0);
    bool grow = a.flag("--grow");
    Node node(home, best_device());
    if (!node.net) fail("Run 'osei init' first.");
    if (!node.lock()) fail("another miner is already running on " + home);
    g_stop = node.stop.get();
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    if (grow && !node.net->trial) {
        std::cout << "Adding a trial expert." << std::endl;
        Model model = node.load_model();
        node.start_trial(model, node.corpus());
    }
    for (u64 done = 0; !node.stop->load() && (rounds == 0 || done < rounds); done++) {
        auto res = node.run_round();
        if (!res) break;
        u64 paid = 0;
        for (const auto& kv : res->paid) paid += kv.second;
        std::string extra = node.net->lr_shift ? "  lr/" + std::to_string(1u << node.net->lr_shift) : "";
        if (node.net->trial) {
            char buf[80];
            snprintf(buf, sizeof buf, "  trial: round %llu, gain %+.5f", (unsigned long long)node.net->trial->age, double(node.net->trial->last_gain_micro) / 1e6);
            extra += buf;
        }
        if (const Entry* e = node.ledger.last("model")) {
            std::string why = e->body.value("why", "");
            if (e->body.value("round", u64(0)) == res->round + 1 && why.rfind("trial expert", 0) == 0 && why != "trial expert trained") {
                char buf[120];
                snprintf(buf, sizeof buf, "\n  -> %s (gain %+.5f after %llu rounds)", why.c_str(), double(e->body.value("gain_micro", int64_t(0))) / 1e6,
                         (unsigned long long)e->body.value("rounds", u64(0)));
                extra += why == "trial expert added" ? "\n  -> trial expert added" : buf;
            }
        }
        printf("round %llu: loss %.4f -> %.4f  merged=%s  paid=%g coins%s\n", (unsigned long long)res->round, res->loss_before,
               res->loss_after, res->merged ? "true" : "false", coins(paid), extra.c_str());
        fflush(stdout);
    }
    node.status({{"state", node.stop->load() ? "stopped" : "idle"}});
    json s = node.summary();
    s.erase("live");
    std::cout << s.dump(2) << std::endl;
}

void chat(const std::string& home, Args& a) {
    GenOptions opt;
    opt.max_new = a.number<size_t>("--tokens").value_or(120);
    opt.temperature = a.number<double>("--temperature").value_or(0.8);
    opt.seed = a.number<u64>("--seed").value_or(0);
    auto receipt = a.value("--receipt");
    if (a.v.empty()) fail("usage: osei chat \"text to continue\"");
    std::string prompt = a.v[0];
    a.v.erase(a.v.begin());
    Chat c(home, best_device());
    std::cout << prompt << std::flush;
    Chat::Reply r = c.ask(prompt, opt, [](const std::string& piece) {
        std::cout << piece << std::flush;
        return true;
    });
    fprintf(stderr, "\n[%zu tokens, %.0f per second, signed by %s]\n", r.tokens, r.seconds > 0 ? double(r.tokens) / r.seconds : 0.0,
            r.receipt["body"]["signer"].get<std::string>().c_str());
    if (receipt) write_file(*receipt, json{{"prompt", prompt}, {"reply", r.text}, {"receipt", r.receipt}}.dump(1));
}

int check_receipt(Args& a) {
    if (a.v.empty()) fail("usage: osei receipt FILE");
    json j = json::parse(read_file(a.v[0]), nullptr, false);
    a.v.erase(a.v.begin());
    bool ok = j.is_object() && j.contains("receipt") && j.value("prompt", json()).is_string() && j.value("reply", json()).is_string() &&
              Chat::matches(j["receipt"], j["prompt"].get<std::string>(), j["reply"].get<std::string>());
    if (!ok) {
        std::cout << "NOT valid: the signature does not fit this prompt and reply." << std::endl;
        return 1;
    }
    const json& b = j["receipt"]["body"];
    std::cout << "Valid. Signed by " << b["signer"].get<std::string>() << "\n  model " << b["model"].get<std::string>().substr(0, 16) << "... (version "
              << b["version"] << ")  seed " << b["seed"] << "  temperature " << b["temperature_milli"].get<double>() / 1000 << std::endl;
    return 0;
}

int main_checked(int argc, char** argv) {
    Args a{std::vector<std::string>(argv + 1, argv + argc)};
    const char* env_home = getenv("OSEI_HOME");
    const char* user_home = getenv("HOME");
    std::string home = a.value("--home").value_or(env_home ? env_home : std::string(user_home ? user_home : ".") + "/.osei");
    if (a.v.empty() || a.flag("--help") || a.flag("-h")) {
        std::cout << HELP << std::endl;
        return 0;
    }
    std::string cmd = a.v[0];
    a.v.erase(a.v.begin());
    int code = 0;
    if (cmd == "init") {
        init(home, a);
    } else if (cmd == "mine") {
        mine(home, a);
    } else if (cmd == "app") {
        uint16_t port = a.number<uint16_t>("--port").value_or(8757);
        if (!a.v.empty()) fail("unknown option: " + a.v[0]);
        code = run_app(home, port);
    } else if (cmd == "chat") {
        chat(home, a);
    } else if (cmd == "agent") {
        std::vector<std::string> commands;
        while (auto c = a.value("-c")) commands.push_back(*c);
        bool yes = a.flag("--yes");
        if (!a.v.empty()) fail("unknown option: " + a.v[0]);
        code = run_agent(home, commands, yes);
    } else if (cmd == "receipt") {
        code = check_receipt(a);
    } else if (cmd == "verify") {
        State st = Node(home, torch::kCPU).verify();
        std::cout << "Ledger and model are consistent.\n  minted " << coins(st.minted) << "  burned " << coins(st.burned)
                  << "  carried over " << coins(st.carry) << std::endl;
    } else if (cmd == "status") {
        std::cout << Node(home, torch::kCPU).summary().dump(2) << std::endl;
    } else if (cmd == "bench") {
        std::string preset = a.value("--preset").value_or("full");
        size_t steps = a.number<size_t>("--steps").value_or(12);
        std::cout << bench(preset, steps, 8).dump(2) << std::endl;
    } else {
        fail("unknown command '" + cmd + "'. Run 'osei --help'.");
    }
    if (!a.v.empty()) fail("unknown option: " + a.v[0]);
    return code;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return main_checked(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
