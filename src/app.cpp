// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// The local page: mine with one button, and chat with the model. It listens on this computer only.
#include <csignal>
#include <iostream>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "agent.hpp"
#include "chat.hpp"
#include "engine.hpp"
#include "http.hpp"

namespace osei {

extern const char* const PAGE_HTML;

namespace {

Server* g_server = nullptr;
void on_signal(int) {
    if (g_server) g_server->stop();
}

// Compare without stopping at the first difference, so timing tells nothing about the token.
bool same(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); i++) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

// The miner runs as a child process, so the page stays quick and a crash cannot take it down.
class Miner {
  public:
    explicit Miner(std::string home) : home_(std::move(home)) {}
    ~Miner() { stop(); }

    bool running() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pid_ > 0 && waitpid(pid_, nullptr, WNOHANG) != 0) pid_ = -1;
        return pid_ > 0;
    }

    bool start() {
        if (running()) return true;
        std::lock_guard<std::mutex> lock(mutex_);
        char self[4096];
        ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
        if (n <= 0) return false;
        self[n] = 0;
        const std::string log_path = home_ + "/miner.log";      // made before the fork: the child must not allocate
        pid_ = fork();
        if (pid_ == 0) {
            int log = open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
            if (log >= 0) {
                dup2(log, 1);
                dup2(log, 2);
            }
            execl(self, self, "--home", home_.c_str(), "mine", static_cast<char*>(nullptr));
            _exit(127);
        }
        return pid_ > 0;
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pid_ > 0) kill(pid_, SIGTERM);      // the miner finishes its current step and saves
    }

  private:
    std::string home_;
    std::mutex mutex_;
    pid_t pid_ = -1;
};

}  // namespace

int run_app(const std::string& home, uint16_t port) {
    Server server(port);
    g_server = &server;
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    const std::string secret = hex(random_bytes(24));
    const std::string hosts[2] = {"127.0.0.1:" + std::to_string(server.port()), "localhost:" + std::to_string(server.port())};
    Miner miner(home);
    Chat chat(home, best_device());
    Node node(home, torch::kCPU);
    std::mutex node_mutex;
    std::string page = PAGE_HTML;
    page.replace(page.find("__TOKEN__"), 9, secret);

    // Load the model in the background, so the page opens at once and the first reply does not wait.
    std::thread warm([&chat] {
        try {
            chat.warm_up();
        } catch (const std::exception&) {
        }
    });

    std::cout << "OSEI: http://127.0.0.1:" << server.port() << std::endl;
    server.serve([&](const Request& req, Response& res) {
        // Only this computer, and only this page, may talk to the node.
        bool host_ok = req.header("host") == hosts[0] || req.header("host") == hosts[1];
        bool post = req.method == "POST";
        if (!host_ok || (post && !same(req.header("x-osei"), secret)) || (!post && req.method != "GET")) {
            res.send(403, "text/plain", "forbidden");
            return;
        }
        auto send_json = [&](const json& j) { res.send(200, "application/json", j.dump()); };
        if (!post && req.path == "/") {
            res.send(200, "text/html; charset=utf-8", page);
        } else if (!post && req.path == "/api/status") {
            json s;
            try {
                std::lock_guard<std::mutex> lock(node_mutex);
                node.reload();
                s = node.summary();
                if (s.value("ready", false)) {
                    s["address"] = node.keys("miner-0").address();
                    s["ethereum"] = linked_ethereum(home, s["address"]);
                }
            } catch (const std::exception& e) {
                s = {{"ready", false}, {"error", e.what()}};
            }
            s["mining"] = miner.running();
            send_json(s);
        } else if (post && req.path == "/api/start") {
            send_json({{"ok", miner.start()}});
        } else if (post && req.path == "/api/stop") {
            miner.stop();
            send_json({{"ok", true}});
        } else if (post && (req.path == "/api/link/message" || req.path == "/api/link")) {
            // Step 1 hands out the text to sign. Step 2 checks the wallet's signature and saves the link.
            json in = json::parse(req.body, nullptr, false);
            try {
                if (!in.is_object()) fail("bad request");
                std::string eth = in.value("ethereum", "");
                for (char& c : eth) c = char(std::tolower(static_cast<unsigned char>(c)));
                if (!eth_address_ok(eth)) fail("that is not an Ethereum address");
                std::lock_guard<std::mutex> lock(node_mutex);
                node.reload();
                if (!node.net) fail("No network here yet. Run: osei init");
                Keys keys = node.keys("miner-0");
                if (req.path == "/api/link/message") {
                    send_json({{"message", link_message(keys.address(), eth)}});
                } else {
                    std::string sig = in.value("sig", "");
                    json link = make_link(keys, eth, unhex(sig.rfind("0x", 0) == 0 ? sig.substr(2) : sig));
                    write_json(home + "/wallet-link.json", link);
                    send_json({{"ok", true}, {"ethereum", eth}});
                }
            } catch (const std::exception& e) {
                send_json({{"ok", false}, {"error", e.what()}});
            }
        } else if (post && req.path == "/api/chat") {
            json in = json::parse(req.body, nullptr, false);
            if (!in.is_object() || !in.value("prompt", json()).is_string()) {
                res.send(400, "text/plain", "bad request");
                return;
            }
            GenOptions opt;
            opt.max_new = in.value("tokens", size_t(120));
            opt.temperature = in.value("temperature", 0.8);
            opt.seed = in.value("seed", u64(0));
            // One JSON object per line. Each piece of text is sent the moment it exists.
            res.begin_stream("application/x-ndjson");
            try {
                Chat::Reply r = chat.ask(in["prompt"].get<std::string>(), opt, [&](const std::string& piece) {
                    return res.write(json{{"text", piece}}.dump() + "\n");
                });
                res.write(json{{"done", true}, {"tokens", r.tokens}, {"seconds", r.seconds}, {"cached", r.cached}, {"stopped", r.stopped}, {"receipt", r.receipt}}.dump() + "\n");
            } catch (const std::exception& e) {
                res.write(json{{"error", e.what()}}.dump() + "\n");
            }
        } else {
            res.send(404, "text/plain", "not found");
        }
    });
    warm.join();
    miner.stop();
    g_server = nullptr;
    return 0;
}

}  // namespace osei
