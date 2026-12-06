#include "ngram.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace mllm {

static constexpr uint64_t GAMMA = 0x9E3779B97F4A7C15ull, M1 = 0xBF58476D1CE4E5B9ull, M2 = 0x94D049BB133111EBull;
static constexpr uint64_t PRIME_1 = 10007;

static uint64_t splitmix64(uint64_t v) {
    v += GAMMA;
    v = (v ^ (v >> 30)) * M1;
    v = (v ^ (v >> 27)) * M2;
    return v ^ (v >> 31);
}

static bool is_prime(uint64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}

NGram::NGram(const ModelSpec& model, int ple_index)
    : spec(model), files(spec::resolve(model.path)) {
    const int heads = (spec.ngram_size - 1) * spec.heads_per_ngram;
    head_dim = spec.ple_embed_dim / heads;
    // _ngram_multipliers: odd, small enough that token * multiplier fits in int64
    const uint64_t seed = spec.ngram_seed + PRIME_1 * ple_index;
    const uint64_t half = std::max<uint64_t>(1, (uint64_t)INT64_MAX / spec.vocab_size / 2);
    for (int i = 0; i < spec.ngram_size; i++) multipliers.push_back(2 * (splitmix64(seed + GAMMA * (i + 1)) % half) + 1);
    // head g's table size: the (g + 1)-th prime from ngram_vocab_size_base, g counted over every n-gram layer's heads
    uint64_t prime = spec.ngram_vocab_base - 1;
    for (int g = 0; g < (ple_index + 1) * heads; g++) {
        do prime++;
        while (!is_prime(prime));
        if (g >= ple_index * heads) sizes.push_back(prime);
    }
    const std::string prefix =
        "model.layers." + std::to_string(spec.ple_layers.at(ple_index)) + ".ple.ple_embedding.ngram_embedding.";
    for (int h = 0; h < heads; h++) {
        const std::string name = prefix + std::to_string(h);
        weight.push_back(&files.at(name + ".weight"));
        scales.push_back(&files.at(name + ".scales"));
        biases.push_back(&files.at(name + ".biases"));
        if (weight[h]->dtype != "U32" || weight[h]->shape != std::vector<int64_t>{(int64_t)sizes[h], head_dim / 8} ||
            scales[h]->dtype != "BF16" || scales[h]->shape[1] * 64 != head_dim)
            throw std::runtime_error(name + ": not a 4-bit, group-64 table of the hashed size");
    }
}

void NGram::rows(std::vector<int32_t>& history, const int32_t* tokens, int n, int32_t* out) const {
    const int order = spec.ngram_size, eos = spec.eos;
    if ((int)history.size() != order - 1) throw std::invalid_argument("NGram::rows: history of ngram_size - 1 tokens");
    std::vector<int32_t> all(history);  // the history, then the new tokens
    all.insert(all.end(), tokens, tokens + n);
    for (int t = 0; t < n; t++) {
        const int at = order - 1 + t;  // the token's index in all
        // _ngram_tokens: x[t], x[t - 1], then each older one reads as eos once a newer one (from t - 1 on) is eos
        uint64_t mixed = 0;
        int32_t previous = 0;
        for (int s = 0; s < order; s++) {
            const int32_t token = s >= 2 && previous == eos ? eos : all[at - s];
            mixed = s ? mixed ^ (uint64_t)token * multipliers[s] : (uint64_t)token * multipliers[0];
            previous = token;
            if (s == 0) continue;
            for (int h = 0; h < spec.heads_per_ngram; h++) {
                const int head = (s - 1) * spec.heads_per_ngram + h;
                out[(size_t)t * heads() + head] = (int32_t)(mixed % sizes[head]);
            }
        }
    }
    history.assign(all.end() - (order - 1), all.end());
}

void NGram::embed(const int32_t* row_ids, int n, uint16_t* out) const {
    for (int t = 0; t < n; t++)
        for (int h = 0; h < heads(); h++) {
            const size_t row = row_ids[(size_t)t * heads() + h];
            const uint32_t* packed = (const uint32_t*)files.data(*weight[h]) + row * (head_dim / 8);
            const uint16_t* row_scales = (const uint16_t*)files.data(*scales[h]) + row * (head_dim / 64);
            const uint16_t* row_biases = (const uint16_t*)files.data(*biases[h]) + row * (head_dim / 64);
            uint16_t* destination = out + ((size_t)t * heads() + h) * head_dim;
            for (int i = 0; i < head_dim; i++) {
                auto bf16 = [](uint16_t value) {
                    const uint32_t bits = (uint32_t)value << 16;
                    float result;
                    memcpy(&result, &bits, 4);
                    return result;
                };
                const float value = bf16(row_scales[i / 64]) * (float)((packed[i / 8] >> (4 * (i % 8))) & 0xF) +
                                    bf16(row_biases[i / 64]);
                uint32_t bits;
                memcpy(&bits, &value, 4);
                destination[i] = (uint16_t)((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
            }
        }
}

}  // namespace mllm
