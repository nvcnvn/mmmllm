// Qwen4's hashed n-gram embedding (mlx_lm qwen4_exp NGramEmbedding) on the CPU. The tables (16 x ~10M rows of 128
// 4-bit values, 11 GB) are memory-mapped from the checkpoint's own files and never enter the GPU weights cache; a
// token touches one row per table.
#pragma once
#include <cstdint>
#include <vector>

#include "safetensors.h"
#include "spec.h"

namespace mllm {

class NGram {
public:
    // ple_index: which n-gram layer (spec.ple_layers' index); the tables of model.layers.<ple_layers[ple_index]>
    NGram(const ModelSpec& spec, int ple_index);

    // Table row per head [n, heads()] of the n tokens after `history` (the ngram_size - 1 tokens before them, oldest
    // first; eos before a sequence's first token), which then becomes the last ngram_size - 1 tokens.
    void rows(std::vector<int32_t>& history, const int32_t* tokens, int n, int32_t* out) const;
    // The rows' embeddings: [n, heads() * head_dim] bf16, head after head.
    void embed(const int32_t* rows, int n, uint16_t* out) const;

    int heads() const { return (int)sizes.size(); }
    std::vector<uint64_t> multipliers, sizes;  // mlx-lm's _mults, _sizes

private:
    const ModelSpec spec;
    int head_dim;
    Safetensors files;
    std::vector<const Tensor*> weight, scales, biases;  // per head
};

}  // namespace mllm
