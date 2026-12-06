// spec check: every field equals the golden spec (written by py/dump_golden.py from spec.py, under its short names).
#include <cassert>
#include <fstream>
#include <nlohmann/json.hpp>

#include "golden.h"

int main() {
    mllm::ModelSpec model = mllm::spec::load(golden::MODEL);
    std::ifstream file(golden::dir(model) + "/spec.json");
    nlohmann::json want = nlohmann::json::parse(file)["spec"];
    assert(want.size() == 12);  // a new spec.py field needs a line here
    assert(model.path == want["path"].get<std::string>());
    assert(model.kinds == want["kinds"].get<std::vector<std::string>>());
    assert(model.hidden == want["hidden"].get<int>() && model.vocab_size == want["vocab"].get<int>());
    assert(model.query_heads == want["n_heads"].get<int>() && model.key_value_heads == want["n_kv_heads"].get<int>() &&
           model.head_dim == want["head_dim"].get<int>());
    assert(model.linear_key_heads == want["lin_k_heads"].get<int>() &&
           model.linear_value_heads == want["lin_v_heads"].get<int>());
    assert(model.linear_key_dim == want["lin_k_dim"].get<int>() && model.linear_value_dim == want["lin_v_dim"].get<int>() &&
           model.conv_kernel == want["conv_kernel"].get<int>());
    assert(model.full_layers().size() + model.linear_layers().size() == (size_t)model.n_layers());

    assert(mllm::spec::resolve(model.path) == model.path);  // a directory is used as-is
    try {
        mllm::spec::resolve("no-such-org/no-such-model");
        assert(!"resolve of a missing model must throw");
    } catch (const std::runtime_error&) {
    }
    assert(model.family == "qwen3_5" && model.hyper_streams == 1 && model.experts == 0 && model.ple_layers.empty());

    // Qwen4-35B-A3B, when downloaded: every field from its config.json (docs/target-qwen4.md item 1.1)
    try {
        mllm::ModelSpec q = mllm::spec::load("mlx-community/Qwen4-35B-A3B-4bit");
        assert(q.family == "qwen4" && q.n_layers() == 40 && q.full_layers().size() == 10 && q.kinds[3] == "full");
        assert(q.hidden == 2048 && q.vocab_size == 248320 && q.query_heads == 16 && q.key_value_heads == 2 &&
               q.head_dim == 256);
        assert(q.linear_key_heads == 16 && q.linear_value_heads == 32 && q.linear_key_dim == 128 &&
               q.linear_value_dim == 128 && q.conv_kernel == 4 && q.conv_dim() == 8192);
        assert(q.output_gate == "sigmoid" && q.hyper_streams == 4 && q.hyper_lowrank == 256);
        assert(q.experts == 256 && q.experts_per_token == 8 && q.expert_intermediate == 512 &&
               q.shared_expert_intermediate == 512);
        assert(q.indexer_heads == 4 && q.indexer_head_dim == 128 && q.indexer_budget == 2048 &&
               q.indexer_compress_ratio == 4);
        assert(q.ngram_size == 3 && q.heads_per_ngram == 8 && q.ngram_vocab_base == 10000000 && q.ngram_seed == 1234 &&
               q.ple_embed_dim == 2048 && q.ple_conv_kernel == 4 && q.ple_layers == std::vector<int>{1});
        assert(q.eos == 248044);
        printf("qwen4 spec ok\n");
    } catch (const std::runtime_error& error) {
        printf("qwen4 spec skipped: %s\n", error.what());
    }
    printf("PASS\n");
}
