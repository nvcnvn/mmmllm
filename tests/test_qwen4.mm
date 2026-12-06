// Qwen4 module checks (docs/target-qwen4.md group 3): each GpuOps op alone, with the real layer weights, on
// py/dump_qwen4_ref.py's fp32 inputs (rounded to bf16), against its fp32 outputs: cos >= 0.9999 unless a check says
// otherwise. Rows: 1 (decode), 8 (a decode batch) and 600 (one prefill chunk), the prompt's first rows.
// `test_qwen4 [module]` runs one module (hyper, router, experts); none: all. Skips when the checkpoint or the dumps aren't there.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "gpu.h"
#include "lanes.h"
#include "safetensors.h"

using mllm::ELEM;

static const char* MODEL = "mlx-community/Qwen4-35B-A3B-4bit";
static constexpr double MIN_COS = 0.9999;

static uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, 4);
    return (uint16_t)((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}
static float from_bf16(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, 4);
    return result;
}

struct Qwen4Test {
    mllm::ModelSpec model;
    id<MTLDevice> device;
    mllm::Weights weights;
    mllm::Memory memory;
    mllm::GpuOps ops;
    mllm::Workspace ws;
    id<MTLCommandQueue> queue;
    mllm::Safetensors reference;  // scenario A: 600 prompt tokens, then 3 decode steps
    bool ok = true;

    Qwen4Test(const mllm::ModelSpec& spec, id<MTLDevice> gpu, const std::string& dumps)
        : model(spec), device(gpu), weights(spec.path, gpu), memory(spec, gpu, 64 * mllm::Memory::unit_of(spec)),
          ops(memory, weights), ws(ops.workspace(600, 8, 4096)), queue([gpu newCommandQueue]),
          reference(dumps + "/A.safetensors") {}

    // The first `rows` rows of reference tensor `key` (F32 [1, T, width]) as floats
    std::vector<float> want(const std::string& key, int rows) {
        const mllm::Tensor& t = reference.at(key);
        const size_t width = t.shape.back();
        assert(t.dtype == "F32" && (size_t)rows * width <= t.numel());
        const float* data = (const float*)reference.data(t);
        return std::vector<float>(data, data + rows * width);
    }
    // ... rounded to bf16 into buffer
    void put(const std::string& key, id<MTLBuffer> buffer, int rows) {
        std::vector<float> values = want(key, rows);
        assert(values.size() * ELEM <= buffer.length);
        uint16_t* out = (uint16_t*)buffer.contents;
        for (size_t i = 0; i < values.size(); i++) out[i] = to_bf16(values[i]);
    }
    static std::vector<float> bf16_values(id<MTLBuffer> buffer, size_t count) {
        std::vector<float> values(count);
        for (size_t i = 0; i < count; i++) values[i] = from_bf16(((const uint16_t*)buffer.contents)[i]);
        return values;
    }
    static std::vector<float> float_values(id<MTLBuffer> buffer, size_t count) {
        const float* data = (const float*)buffer.contents;
        return std::vector<float>(data, data + count);
    }

    // cos and max |diff| of got against want; prints one line, records a failure below min_cos
    void check(const std::string& what, const std::vector<float>& got, const std::vector<float>& want,
               double min_cos = MIN_COS) {
        assert(got.size() == want.size());
        double dot = 0, got_squared = 0, want_squared = 0, worst = 0;
        for (size_t i = 0; i < got.size(); i++) {
            dot += (double)got[i] * want[i], got_squared += (double)got[i] * got[i], want_squared += (double)want[i] * want[i];
            worst = std::fmax(worst, std::fabs((double)got[i] - want[i]));
        }
        const double cos = got_squared == 0 && want_squared == 0 ? 1 : dot / std::sqrt(got_squared * want_squared);
        const bool pass = cos >= min_cos;
        ok &= pass;
        printf("  %-34s cos %.7f  max |diff| %-10.3g%s\n", what.c_str(), cos, worst, pass ? "" : "  FAIL");
    }

    // rows as decode (1 and 8: that many requests of one token) or a prefill chunk (one request of `rows` tokens)
    void shape(int rows) {
        const bool decode = rows <= 8;
        ws.request_count = decode ? rows : 1, ws.tokens_per_request = decode ? 1 : rows;
    }
    void run(const std::function<void()>& encode) {
        @autoreleasepool {
            mllm::encode_and_wait(queue, ws, encode);
        }
    }

    // fp32 logits, the picked set (a swap with the reference's is fine only within 1e-3 of logit), their weights
    void router() {
        const int k = model.experts_per_token, experts = model.experts;
        for (int layer : {0, 3})
            for (int rows : {1, 8, 600}) {
                const std::string at = "c0/L" + std::to_string(layer) + "/", suffix = ", layer " + std::to_string(layer) +
                                                                                       ", " + std::to_string(rows) + " rows";
                shape(rows);
                put(at + "mlp_hc/mixed", ws.normalized, rows);
                run([&] { ops.route(layer, ws); });
                const std::vector<float> logits = float_values(ws.router_logits, (size_t)rows * experts),
                                         want_logits = want(at + "router_logits", rows);
                check("logits" + suffix, logits, want_logits);
                const mllm::Tensor& ids_tensor = reference.at(at + "topk_ids");
                const int32_t* want_ids = (const int32_t*)reference.data(ids_tensor);
                const std::vector<float> want_weights = want(at + "topk_weights", rows);
                const int32_t* ids = (const int32_t*)ws.expert_ids.contents;
                const float* weights = (const float*)ws.expert_weights.contents;
                int swaps = 0, bad_swaps = 0;
                std::vector<float> got_sorted, want_sorted;  // weights in the reference's (ascending id) order
                for (int r = 0; r < rows; r++) {
                    std::map<int, float> got;
                    for (int j = 0; j < k; j++) got[ids[r * k + j]] = weights[r * k + j];
                    float kth = INFINITY;  // the reference's smallest picked logit
                    for (int j = 0; j < k; j++) kth = std::fmin(kth, want_logits[(size_t)r * experts + want_ids[r * k + j]]);
                    for (int j = 0; j < k; j++) {
                        const int id = want_ids[r * k + j];
                        if (got.count(id)) {
                            got_sorted.push_back(got[id]), want_sorted.push_back(want_weights[r * k + j]);
                            continue;
                        }
                        swaps++;
                        bad_swaps += want_logits[(size_t)r * experts + id] - kth > 1e-3f;
                    }
                }
                printf("  %-34s %d swapped of %d picks, %d not near-ties%s\n", ("experts" + suffix).c_str(), swaps,
                       rows * k, bad_swaps, bad_swaps ? "  FAIL" : "");
                ok &= bad_swaps == 0;
                check("weights" + suffix, got_sorted, want_sorted);
            }
    }

    // SparseMoeBlock's output from the reference's picks (its ids and weights: a near-tie swap would differ by design)
    void experts() {
        const int k = model.experts_per_token;
        for (int layer : {0, 3})
            for (int rows : {1, 8, 600}) {
                const std::string at = "c0/L" + std::to_string(layer) + "/", suffix = ", layer " + std::to_string(layer) +
                                                                                       ", " + std::to_string(rows) + " rows";
                shape(rows);
                put(at + "mlp_hc/mixed", ws.normalized, rows);
                const mllm::Tensor& ids = reference.at(at + "topk_ids");
                memcpy(ws.expert_ids.contents, reference.data(ids), (size_t)rows * k * sizeof(int32_t));
                const std::vector<float> weights = want(at + "topk_weights", rows);
                memcpy(ws.expert_weights.contents, weights.data(), weights.size() * sizeof(float));
                const double seconds = mllm::encode_and_wait(queue, ws, [&] { ops.experts(layer, ws); });
                check("moe_out" + suffix, bf16_values(ws.projected, (size_t)rows * model.hidden), want(at + "moe_out", rows));
                printf("  %-34s %.3f ms GPU\n", "", seconds * 1e3);
            }
    }

    // GatedResidual of both connections (layers 0, 3) and the mixer; _inject after attention
    void hyper() {
        const int streams = model.hyper_streams, hidden = model.hidden;
        for (int layer : {0, 3})
            for (int rows : {1, 8, 600}) {
                const std::string at = "c0/L" + std::to_string(layer) + "/", suffix = ", layer " + std::to_string(layer) +
                                                                                       ", " + std::to_string(rows) + " rows";
                shape(rows);
                for (bool mlp : {false, true}) {
                    put(at + (mlp ? "h_mid" : "h_in"), ws.residual, rows);
                    run([&] { ops.hyper_mix(layer, mlp, ws); });
                    const std::string name = mlp ? "mlp_hc" : "attn_hc";
                    check(name + " mixed" + suffix, bf16_values(ws.normalized, (size_t)rows * hidden), want(at + name + "/mixed", rows));
                    check(name + " inject" + suffix,
                          float_values(mlp ? ws.mlp_inject : ws.attention_inject, (size_t)rows * streams),
                          want(at + name + "/inject", rows));
                }
                // h_mid = _inject(h_in, attn_out, inject), inject from hyper_mix on h_in
                put(at + "h_in", ws.residual, rows);
                put(at + "attn_out", ws.projected, rows);
                run([&] {
                    ops.hyper_mix(layer, false, ws);
                    ops.hyper_inject(false, ws);
                });
                check("inject (h_mid)" + suffix, bf16_values(ws.residual, (size_t)rows * streams * hidden), want(at + "h_mid", rows));
            }
        for (int rows : {1, 8, 600}) {
            shape(rows);
            put("c0/L3/h_out", ws.residual, rows);
            run([&] { ops.mix_final_streams(ws); });
            check("mixer, " + std::to_string(rows) + " rows", bf16_values(ws.normalized, (size_t)rows * hidden),
                  want("mixer_out", rows));
        }
    }
};

int main(int argc, char** argv) {
    mllm::ModelSpec model;
    try {
        model = mllm::spec::load(MODEL);
    } catch (const std::runtime_error& error) {
        printf("skipped: %s\n", error.what());
        return 0;
    }
    const std::string dumps = mllm::spec::cache_dir() + "/golden/qwen4-modules";
    if (!std::filesystem::exists(dumps + "/A.safetensors")) {
        printf("skipped: no %s/A.safetensors (py/dump_qwen4_ref.py)\n", dumps.c_str());
        return 0;
    }
    Qwen4Test test(model, MTLCreateSystemDefaultDevice(), dumps);
    const std::map<std::string, void (Qwen4Test::*)()> modules{{"hyper", &Qwen4Test::hyper}, {"router", &Qwen4Test::router},
                                                                    {"experts", &Qwen4Test::experts}};
    for (const auto& [name, module] : modules) {
        if (argc > 1 && name != argv[1]) continue;
        printf("%s\n", name.c_str());
        (test.*module)();
    }
    printf(test.ok ? "PASS\n" : "FAIL\n");
    return test.ok ? 0 : 1;
}
