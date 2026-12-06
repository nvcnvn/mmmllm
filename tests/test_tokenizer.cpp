// tokenizer check: encode == golden for every string, encode_chat == golden for every chat, and streaming
// golden token sequences through a Detokenizer gives Python's segments byte for byte (push per id, then flush).
#include <cassert>
#include <chrono>
#include <fstream>
#include <random>
#include <nlohmann/json.hpp>

#include "golden.h"
#include "spec.h"
#include "tokenizer.h"

static std::vector<int> golden_ids(const mllm::Safetensors& tokens, const std::string& name) {
    const mllm::Tensor& tensor = tokens.at(name);
    assert(tensor.dtype == "I32");
    std::vector<int> ids(tensor.numel());
    for (size_t i = 0; i < ids.size(); i++) ids[i] = golden::load<int32_t>(tokens.data(tensor), i);
    return ids;
}

static bool same(const std::string& what, const std::vector<int>& got, const std::vector<int>& want) {
    if (got == want) return true;
    size_t i = 0;
    while (i < got.size() && i < want.size() && got[i] == want[i]) i++;
    fprintf(stderr, "%s: %zu vs %zu ids, first diff at %zu: %d vs %d\n", what.c_str(), got.size(), want.size(), i,
            i < got.size() ? got[i] : -1, i < want.size() ? want[i] : -1);
    return false;
}

// Every golden string: encode == golden "str/NN"
static bool check_strings(const mllm::Tokenizer& tokenizer, const nlohmann::json& strings,
                          const mllm::Safetensors& tokens) {
    bool ok = true;
    for (size_t i = 0; i < strings.size(); i++) {
        char key[16];
        snprintf(key, sizeof key, "str/%02zu", i);
        ok &= same(key, tokenizer.encode(strings[i].get<std::string>()), golden_ids(tokens, key));
    }
    return ok;
}

// Every golden chat: encode_chat == golden "chat/N"
static bool check_chats(const mllm::Tokenizer& tokenizer, const nlohmann::json& chats, const mllm::Safetensors& tokens) {
    bool ok = true;
    for (size_t i = 0; i < chats.size(); i++) {
        std::vector<mllm::Message> messages;
        for (const auto& message : chats[i])
            messages.push_back({message["role"].get<std::string>(), message["content"].get<std::string>()});
        std::string key = "chat/" + std::to_string(i);
        ok &= same(key, tokenizer.encode_chat(messages), golden_ids(tokens, key));
    }
    return ok;
}

// One golden sequence through a Detokenizer: each push, then the flush, gives the next golden segment.
// held counts the pushes that returned nothing yet.
static bool check_detokenizer_sequence(const mllm::Tokenizer& tokenizer, const nlohmann::json& sequence,
                                       size_t sequence_number, size_t& held) {
    auto ids = sequence["ids"].get<std::vector<int>>();
    auto want = sequence["segments"].get<std::vector<std::string>>();
    assert(want.size() == ids.size() + 1);
    mllm::Detokenizer detokenizer = tokenizer.detokenizer();
    for (size_t i = 0; i <= ids.size(); i++) {
        std::string got = i < ids.size() ? detokenizer.push(ids[i]) : detokenizer.flush();
        if (got != want[i]) {
            fprintf(stderr, "detok %zu: segment %zu = '%s', want '%s'\n", sequence_number, i, got.c_str(),
                    want[i].c_str());
            return false;
        }
        held += got.empty();
    }
    return true;
}

// BPE is n log n in a pre-token's length: 32K random letters (one pre-token) encode in well under 100 ms
static double check_long_word_speed(const mllm::Tokenizer& tokenizer) {
    std::mt19937 random(1);
    std::string letters(32768, 'a');
    for (char& letter : letters) letter = 'a' + random() % 26;
    auto start = std::chrono::steady_clock::now();
    size_t id_count = tokenizer.encode(letters).size();
    double milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    assert(id_count > 0 && milliseconds < 100);
    return milliseconds;
}

// continue_chat: a reply as generated (ending in the model's <|im_end|>, or cut short) plus the next message equals
// encode_chat of the same turns, when the reply carries no reasoning for the template to drop
static void check_continue_chat(const mllm::Tokenizer& tokenizer) {
    const std::vector<int> want =
        tokenizer.encode_chat({{"user", "Hi there"}, {"assistant", "Hello!"}, {"user", "Bye"}});
    std::vector<int> reply = tokenizer.encode("<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\nHello!");
    assert(tokenizer.continue_chat(reply, "Bye") == want);  // cut at max_tokens
    reply.push_back(tokenizer.encode("<|im_end|>")[0]);
    assert(tokenizer.eos.count(reply.back()) && tokenizer.continue_chat(reply, "Bye") == want);
}

// Qwen4's tokenizer (no NFC) and chat template against transformers (py/dump_qwen4_chat.py): every string, every
// golden chat at effort high / off / low, and continue_chat equal to encode_chat of the whole chat. Skipped without
// the checkpoint or the reference.
static void check_qwen4() {
    mllm::ModelSpec model;
    try {
        model = mllm::spec::load("mlx-community/Qwen4-35B-A3B-4bit");
    } catch (const std::runtime_error&) {
        printf("qwen4: skipped (no checkpoint)\n");
        return;
    }
    std::ifstream file(mllm::spec::cache_dir() + "/golden/qwen4-chat.json");
    if (!file) {
        printf("qwen4: skipped (no golden/qwen4-chat.json: py/dump_qwen4_chat.py)\n");
        return;
    }
    const nlohmann::json want = nlohmann::json::parse(file);
    const mllm::Tokenizer tokenizer(model.path);
    bool ok = true;
    for (const auto& string : want["strings"])
        ok &= same("qwen4 string", tokenizer.encode(string[0].get<std::string>()), string[1].get<std::vector<int>>());
    for (const auto& chat : want["chats"]) {
        std::vector<mllm::Message> messages;
        for (const auto& message : chat["messages"])
            messages.push_back({message["role"].get<std::string>(), message["content"].get<std::string>()});
        const std::string effort = chat["effort"].get<std::string>();
        ok &= same("qwen4 chat at effort " + effort, tokenizer.encode_chat(messages, effort), chat["ids"].get<std::vector<int>>());
    }
    // a reply as generated (reasoning</think>content<|im_end|> after the prompt's "<think>"), then one more user turn
    const std::vector<mllm::Message> first{{"user", "Hi there"}};
    std::vector<int> history = tokenizer.encode_chat(first);
    for (int token : tokenizer.encode("hmm</think>Hello!<|im_end|>")) history.push_back(token);
    ok &= same("qwen4 continue_chat", tokenizer.continue_chat(history, "Bye?"),
               tokenizer.encode_chat({{"user", "Hi there"}, {"assistant", "<think>hmm</think>Hello!"}, {"user", "Bye?"}}));
    assert(ok);
    printf("qwen4: %zu strings, %zu chats equal transformers'\n", want["strings"].size(), want["chats"].size());
}

int main() {
    check_qwen4();
    mllm::ModelSpec model = mllm::spec::load(golden::MODEL);
    std::string directory = golden::dir(model);
    std::ifstream file(directory + "/spec.json");
    nlohmann::json want = nlohmann::json::parse(file);
    mllm::Safetensors tokens(directory + "/tokens.safetensors");
    mllm::Tokenizer tokenizer(model.path);
    assert(tokenizer.eos == want["eos"].get<std::set<int>>());

    bool ok = check_strings(tokenizer, want["strings"], tokens);
    ok &= check_chats(tokenizer, want["chat"], tokens);
    size_t held = 0, sequences = 0;
    for (const auto& sequence : want["detok"]) ok &= check_detokenizer_sequence(tokenizer, sequence, sequences++, held);
    assert(ok);

    check_continue_chat(tokenizer);
    double milliseconds = check_long_word_speed(tokenizer);
    mllm::Detokenizer bad = tokenizer.detokenizer();
    assert(bad.push(-5) == "!");  // out-of-range ids (negative too) decode as "!", never read out of bounds

    printf("32K letters in %.1f ms\n", milliseconds);
    printf("%zu strings, %zu chats, %zu detok sequences (%zu held-back pushes) equal golden\nPASS\n",
           want["strings"].size(), want["chat"].size(), sequences, held);
}
