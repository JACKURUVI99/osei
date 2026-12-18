// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 JACKURUVI99 and the OSEI contributors
// Talking to the model: text in, text out, with a signed receipt.
#pragma once
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "ds.hpp"
#include "engine.hpp"
#include "tokenizer.hpp"

namespace osei {

class Chat {
  public:
    struct Reply {
        std::string text;
        json receipt;           // who answered, with which model and settings, signed
        size_t tokens = 0;
        double seconds = 0;
        bool cached = false;
        bool stopped = false;   // the reader stopped it before the end
    };
    // Called with each new piece of text as it is produced. Return false to stop.
    using OnText = std::function<bool(const std::string&)>;

    Chat(std::string home, torch::Device device);
    // Empty if the chat can be used, else the reason it cannot.
    std::string problem();
    // Loads the model now, so the first question does not wait for it.
    void warm_up();
    Reply ask(const std::string& prompt, GenOptions opt, const OnText& on_text = {});

    // True if the receipt is signed by the key it names.
    static bool check_receipt(const json& receipt);
    // True if the receipt is for exactly this prompt and reply.
    static bool matches(const json& receipt, const std::string& prompt, const std::string& reply);

  private:
    void refresh();
    std::string home_;
    torch::Device device_;
    std::mutex mutex_;                  // one reply at a time
    std::unique_ptr<Model> model_;
    std::optional<Tokenizer> tok_;
    u64 version_ = ~u64(0);
    std::string model_hash_;
    LruCache<std::string, Reply> cache_{64};    // the same question with the same settings gives the same reply
};

// The longest front part of `bytes` that does not end in the middle of a UTF-8 character.
size_t utf8_whole(const std::string& bytes);

}  // namespace osei
