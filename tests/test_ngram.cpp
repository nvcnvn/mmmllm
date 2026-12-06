// Qwen4's n-gram embedding on the CPU (docs/target-qwen4.md group 3) against py/dump_qwen4_ref.py: the hash constants
// equal mlx-lm's _mults / _sizes, the table rows are exact (D: 40 tokens with eos inside, fresh history; A: 600
// tokens then 3 decode steps, the history carried across calls), and the embedding reaches cos >= 0.9999 against the
// fp32 forward. No GPU, one thread. Skips without the checkpoint or the dumps.
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "ngram.h"

static bool ok = true;

static bool check_cos(const char* what, const uint16_t* got, const float* want, size_t count) {
    double dot = 0, got_squared = 0, want_squared = 0;
    for (size_t i = 0; i < count; i++) {
        const uint32_t bits = (uint32_t)got[i] << 16;
        float value;
        memcpy(&value, &bits, 4);
        dot += (double)value * want[i], got_squared += (double)value * value, want_squared += (double)want[i] * want[i];
    }
    const double cos = dot / std::sqrt(got_squared * want_squared);
    printf("  %-30s cos %.7f%s\n", what, cos, cos >= 0.9999 ? "" : "  FAIL");
    return cos >= 0.9999;
}

static bool rows_equal(const char* what, const std::vector<int32_t>& got, const mllm::Safetensors& file, const std::string& key) {
    const mllm::Tensor& t = file.at(key);
    assert(t.dtype == "I32" && t.numel() == got.size());
    const bool equal = !memcmp(got.data(), file.data(t), t.nbytes);
    printf("  %-30s %zu rows %s\n", what, got.size(), equal ? "exact" : "DIFFER  FAIL");
    return equal;
}

int main() {
    mllm::ModelSpec model;
    try {
        model = mllm::spec::load("mlx-community/Qwen4-35B-A3B-4bit");
    } catch (const std::runtime_error& error) {
        printf("skipped: %s\n", error.what());
        return 0;
    }
    const std::string dumps = mllm::spec::cache_dir() + "/golden/qwen4-modules";
    if (!std::filesystem::exists(dumps + "/D.safetensors")) {
        printf("skipped: no %s/D.safetensors (py/dump_qwen4_ref.py)\n", dumps.c_str());
        return 0;
    }
    const auto start = std::chrono::steady_clock::now();
    const mllm::NGram ngram(model, 0);
    mllm::Safetensors d(dumps + "/D.safetensors"), a(dumps + "/A.safetensors");
    const int heads = ngram.heads(), width = model.ple_embed_dim;

    const int64_t* mults = (const int64_t*)d.data(d.at("mults"));
    const int64_t* sizes = (const int64_t*)d.data(d.at("sizes"));
    bool constants = ngram.multipliers.size() == 3 && ngram.sizes.size() == 16;
    for (size_t i = 0; constants && i < ngram.multipliers.size(); i++) constants &= (int64_t)ngram.multipliers[i] == mults[i];
    for (size_t i = 0; constants && i < ngram.sizes.size(); i++) constants &= (int64_t)ngram.sizes[i] == sizes[i];
    printf("  %-30s %s\n", "multipliers, table sizes", constants ? "equal" : "DIFFER  FAIL");
    ok &= constants;

    // D: 40 tokens from a fresh history (eos eos)
    const mllm::Tensor& ids = d.at("ids");
    const int n = (int)ids.shape[1];
    std::vector<int32_t> history(model.ngram_size - 1, model.eos), rows((size_t)n * heads);
    ngram.rows(history, (const int32_t*)d.data(ids), n, rows.data());
    ok &= rows_equal("D rows (eos inside)", rows, d, "ngram_rows");
    std::vector<uint16_t> embedding((size_t)n * width);
    ngram.embed(rows.data(), n, embedding.data());
    ok &= check_cos("D embedding", embedding.data(), (const float*)d.data(d.at("ngram_emb")), embedding.size());

    // A: 600 tokens, then one token per call, the history carried over
    history.assign(model.ngram_size - 1, model.eos);
    for (int call = 0; call < 4; call++) {
        const std::string at = "c" + std::to_string(call);
        const mllm::Tensor& call_ids = a.at(at + "/ids");
        const int tokens = (int)call_ids.shape[1];
        rows.assign((size_t)tokens * heads, 0);
        ngram.rows(history, (const int32_t*)a.data(call_ids), tokens, rows.data());
        const std::string what = "A call " + std::to_string(call) + " rows";
        ok &= rows_equal(what.c_str(), rows, a, at + "/L1/ngram_rows");
        embedding.assign((size_t)tokens * width, 0);
        ngram.embed(rows.data(), tokens, embedding.data());
        const std::string emb = "A call " + std::to_string(call) + " embedding";
        ok &= check_cos(emb.c_str(), embedding.data(), (const float*)a.data(a.at(at + "/L1/ngram_emb")), embedding.size());
    }
    printf("%.2f s\n%s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
           ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
