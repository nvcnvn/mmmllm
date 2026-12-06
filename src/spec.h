// ModelSpec: the shapes every other component is sized from. Plain data, read from config.json (py/mmmllm/spec.py).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace mllm {

struct ModelSpec {
    std::string path;
    std::vector<std::string> kinds;  // per layer: "full" | "linear"
    int hidden, vocab_size;
    int query_heads, key_value_heads, head_dim;  // full attention
    int linear_key_heads, linear_value_heads, linear_key_dim, linear_value_dim, conv_kernel;  // Gated DeltaNet
    std::string family = "qwen3_5";  // "qwen3_5" (3.5 / 3.6) | "qwen4" (docs/target-qwen4.md; GpuOps refuses it so far)
    // Qwen4 only (defaults = Qwen3.5: one stream, dense MLP, no indexer, no n-gram layer)
    std::string output_gate = "silu";  // the linear layers' gated norm: silu (3.5) | sigmoid (4)
    int hyper_streams = 1, hyper_lowrank = 0;                 // hyper-connections: hc_count streams of `hidden`
    int experts = 0, experts_per_token = 0, expert_intermediate = 0, shared_expert_intermediate = 0;  // MoE
    int indexer_heads = 0, indexer_head_dim = 0, indexer_budget = 0, indexer_compress_ratio = 0;   // QSA indexer
    // n-gram embedding (PLE): ngram_size-grams hashed into heads_per_ngram tables per n, ple_layers 0-based
    int ngram_size = 0, heads_per_ngram = 0, ple_embed_dim = 0, ple_conv_kernel = 0;
    long long ngram_vocab_base = 0;
    uint64_t ngram_seed = 0;
    std::vector<int> ple_layers;
    int eos = -1;  // text_config eos_token_id (the n-gram hash reads it)
    // The MTP draft head's weights: one more full-attention layer, its K/V in every page unit after the model's full layers
    // (docs/speculative.md). From tools/spec/mtp.py (weights_dir/mtp/mtp.safetensors), else $MLLM_DRAFT (the Python
    // wrapper downloads the head's HF repo and sets it); empty = no head, plain decode.
    std::string mtp_file;
    bool mtp = false;

    int n_layers() const { return (int)kinds.size(); }
    std::vector<int> full_layers() const { return layers_of("full"); }
    std::vector<int> linear_layers() const { return layers_of("linear"); }
    int conv_dim() const { return 2 * linear_key_heads * linear_key_dim + linear_value_heads * linear_value_dim; }

private:
    std::vector<int> layers_of(const char* kind) const;
};

namespace spec {
// Repo id or local dir -> local dir. A repo id must already be in $HF_HOME/hub; never downloads.
std::string resolve(const std::string& model);
ModelSpec load(const std::string& model);
// ane.py CACHE: $MLLM_CACHE, else /Volumes/T5/cache/mllm when T5 is mounted, else ~/Library/Caches/mllm.
std::string cache_dir();
// Mirrors ane.py _model_key (lives here until ane is ported): cache dir name unique to these weights (resolved path + size/mtime of config and weights).
std::string model_key(const std::string& path);
// <cache>/weights/<model_key>-v3: the weights as GpuOps reads them (memory.mm aligned_weight_files) and mtp/mtp.safetensors
std::string weights_dir(const std::string& path);
}  // namespace spec

}  // namespace mllm
