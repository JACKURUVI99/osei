// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
#include "http.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include "base.hpp"

namespace osei {
namespace {

const size_t MAX_HEAD = 16 * 1024, MAX_BODY = 1024 * 1024;
const int MAX_OPEN = 32;        // connections served at the same time

const char* reason(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 413: return "Payload Too Large";
        default: return "Error";
    }
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// Read one request. Returns false if it is malformed, too large or too slow.
bool read_request(int fd, Request& req) {
    std::string buf;
    size_t head_end = std::string::npos;
    char chunk[4096];
    while ((head_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > MAX_HEAD) return false;
        ssize_t n = recv(fd, chunk, sizeof chunk, 0);
        if (n <= 0) return false;
        buf.append(chunk, size_t(n));
    }
    std::string head = buf.substr(0, head_end);
    size_t line_end = head.find("\r\n");
    std::string first = head.substr(0, line_end);
    size_t a = first.find(' '), b = first.rfind(' ');
    if (a == std::string::npos || b == a) return false;
    req.method = first.substr(0, a);
    req.path = first.substr(a + 1, b - a - 1);
    req.path = req.path.substr(0, req.path.find('?'));
    while (line_end != std::string::npos) {
        size_t next = head.find("\r\n", line_end + 2);
        std::string line = head.substr(line_end + 2, next == std::string::npos ? std::string::npos : next - line_end - 2);
        size_t colon = line.find(':');
        if (colon != std::string::npos) req.headers[lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
        line_end = next;
    }
    size_t want = 0;
    std::string len = req.header("content-length");
    if (!len.empty()) {
        if (len.size() > 7 || len.find_first_not_of("0123456789") != std::string::npos) return false;
        want = std::stoul(len);
    }
    if (want > MAX_BODY) return false;
    req.body = buf.substr(head_end + 4);
    while (req.body.size() < want) {
        ssize_t n = recv(fd, chunk, sizeof chunk, 0);
        if (n <= 0) return false;
        req.body.append(chunk, size_t(n));
    }
    req.body.resize(want);
    return true;
}

}  // namespace

bool Response::raw(const std::string& data) {
    size_t done = 0;
    while (alive_ && done < data.size()) {
        ssize_t n = ::send(fd_, data.data() + done, data.size() - done, MSG_NOSIGNAL);
        if (n <= 0) alive_ = false;
        else done += size_t(n);
    }
    return alive_;
}

static std::string head(int code, const std::string& type) {
    return "HTTP/1.1 " + std::to_string(code) + " " + reason(code) + "\r\nContent-Type: " + type +
           "\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n";
}

void Response::send(int code, const std::string& type, const std::string& body) {
    started_ = true;
    raw(head(code, type) + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
}

void Response::begin_stream(const std::string& type) {
    started_ = streaming_ = true;
    raw(head(200, type) + "Transfer-Encoding: chunked\r\n\r\n");
}

bool Response::write(const std::string& piece) {
    if (piece.empty()) return alive_;
    char size[20];
    snprintf(size, sizeof size, "%zx\r\n", piece.size());
    return raw(size + piece + "\r\n");
}

void Response::end() {
    if (streaming_) raw("0\r\n\r\n");
    streaming_ = false;
}

Server::Server(uint16_t port) {
    fd_ = socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);      // this computer only
    if (fd_ < 0 || bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || listen(fd_, 16) != 0) {
        if (fd_ >= 0) close(fd_);
        fail("cannot open port " + std::to_string(port));
    }
    socklen_t len = sizeof addr;
    getsockname(fd_, reinterpret_cast<sockaddr*>(&addr), &len);
    port_ = ntohs(addr.sin_port);
}

Server::~Server() {
    stop();
    for (int i = 0; i < 200 && open_ > 0; i++) usleep(10'000);     // let open replies finish
    if (fd_ >= 0) close(fd_);
}

void Server::stop() { stop_ = true; }

void Server::serve(const Handler& handler) {
    while (!stop_) {
        pollfd p{fd_, POLLIN, 0};
        if (poll(&p, 1, 200) <= 0) continue;
        int c = accept(fd_, nullptr, nullptr);
        if (c < 0) continue;
        if (open_ >= MAX_OPEN) {
            close(c);
            continue;
        }
        timeval limit{10, 0};       // a slow or silent client cannot hold a thread for long
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit);
        setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof limit);
        int yes = 1;
        setsockopt(c, IPPROTO_TCP, 1 /* TCP_NODELAY */, &yes, sizeof yes);     // send each piece at once
        open_++;
        std::thread([this, c, handler] {
            Request req;
            Response res(c);
            try {
                if (read_request(c, req)) handler(req, res);
                else res.send(400, "text/plain", "bad request");
            } catch (const std::exception& e) {
                if (!res.started()) res.send(500, "text/plain", "error");
            }
            res.end();
            shutdown(c, SHUT_RDWR);
            close(c);
            open_--;
        }).detach();
    }
}

}  // namespace osei
