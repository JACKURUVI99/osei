// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// A small HTTP server for the local miner and chat page.
// One thread per connection, so a long streamed reply never blocks the status poll.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <string>

namespace osei {

struct Request {
    std::string method, path, body;
    std::map<std::string, std::string> headers;     // names in lower case
    std::string header(const std::string& name) const {
        auto it = headers.find(name);
        return it == headers.end() ? "" : it->second;
    }
};

class Response {
  public:
    explicit Response(int fd) : fd_(fd) {}
    // A whole reply at once.
    void send(int code, const std::string& type, const std::string& body);
    // A reply sent piece by piece, as it is produced.
    void begin_stream(const std::string& type);
    bool write(const std::string& piece);       // false once the reader has gone away
    void end();
    bool started() const { return started_; }

  private:
    bool raw(const std::string& data);
    int fd_;
    bool started_ = false, streaming_ = false, alive_ = true;
};

using Handler = std::function<void(const Request&, Response&)>;

class Server {
  public:
    explicit Server(uint16_t port);     // listens on 127.0.0.1 only; port 0 picks a free one
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;
    uint16_t port() const { return port_; }
    void serve(const Handler& handler);     // runs until stop() is called
    void stop();

  private:
    int fd_ = -1;
    uint16_t port_ = 0;
    std::atomic<bool> stop_{false};
    std::atomic<int> open_{0};
};

}  // namespace osei
