// Qwen4 module checks (docs/target-qwen4.md group 3): each GpuOps op alone, with the real layer weights, on
// py/dump_qwen4_ref.py's fp32 inputs (rounded to bf16), against its fp32 outputs: cos >= 0.9999 unless a check says
// otherwise. Rows: 1 (decode), 8 (a decode batch) and 600 (one prefill chunk), the prompt's first rows.
// `test_qwen4 [module]` runs one module (hyper, router, experts, gdn, attention, ple, indexer, stack, lanes, cache, batch, long_context, workspace); none: all. Skips when the checkpoint or the dumps aren't there.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <set>

#include "ngram.h"
#include "program.h"
#include <string>
#include <vector>

#include "budget.h"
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
    std::map<std::string, std::unique_ptr<mllm::Safetensors>> scenarios;  // A, B (2 chunks of 300), on first use
    mllm::StepTables tables;
    // 1024-row chunks up to 16k of context (long_context), allocated before any module freezes the memory
    mllm::Workspace long_ws;
    mllm::StepTables long_tables;
    uint64_t step = 0;
    bool ok = true;

    Qwen4Test(const mllm::ModelSpec& spec, id<MTLDevice> gpu, const std::string& dumps)
        : model(spec), device(gpu), weights(spec.path, gpu), memory(spec, gpu, 640 * mllm::Memory::unit_of(spec)),
          ops(memory, weights), ws(ops.workspace(600, 8, 4096)), queue([gpu newCommandQueue]),
          reference(dumps + "/A.safetensors"), tables(memory.step_tables(8, 4096)),
          long_ws(ops.workspace(1024, 1, 16384)), long_tables(memory.step_tables(1, 16384)), dumps(dumps) {}
    std::string dumps;

    // The arena: one request, its state slot in units 0 .. state_units - 1, its pages in the units after
    const mllm::Safetensors& scenario(const std::string& name) {
        auto& file = scenarios[name];
        if (!file) file = std::make_unique<mllm::Safetensors>(dumps + "/" + name + ".safetensors");
        return *file;
    }
    void clear_arena() { memset(memory.arena_buffer.contents, 0, memory.arena_buffer.length); }
    void set_table(int pos, int n) {
        std::vector<uint32_t> state(memory.state_units), pages((pos + n + 31) / 32);
        for (uint32_t u = 0; u < state.size(); u++) state[u] = u;
        for (uint32_t p = 0; p < pages.size(); p++) pages[p] = memory.state_units + p;
        ws.step_table = tables.begin(step + 1, step), step++;
        tables.write(ws.step_table, {{pos, n, pages, state}});
        ws.request_count = 1, ws.tokens_per_request = n;
    }
    const uint8_t* arena(size_t unit, size_t offset) const {
        return (const uint8_t*)memory.arena_buffer.contents + unit * memory.arena.unit_bytes + offset;
    }
    // F32 tensor `key` of scenario file `file`, all of it
    static std::vector<float> all(const mllm::Safetensors& file, const std::string& key) {
        const mllm::Tensor& t = file.at(key);
        const float* data = (const float*)file.data(t);
        return std::vector<float>(data, data + t.numel());
    }
    // ... its first `rows` rows (of [1, T, width]) into buffer as bf16
    static void put_rows(const mllm::Safetensors& file, const std::string& key, id<MTLBuffer> buffer, int rows) {
        std::vector<float> values = all(file, key);
        values.resize((size_t)rows * file.at(key).shape.back());
        for (size_t i = 0; i < values.size(); i++) ((uint16_t*)buffer.contents)[i] = to_bf16(values[i]);
    }

    // Rows first .. first + n - 1 of F32 tensor `key` ([1, T, width])
    static std::vector<float> rows_of(const mllm::Safetensors& file, const std::string& key, int first, int n) {
        const mllm::Tensor& t = file.at(key);
        const size_t width = t.shape.back();
        const float* data = (const float*)file.data(t) + first * width;
        return std::vector<float>(data, data + n * width);
    }
    static void put_values(id<MTLBuffer> buffer, const std::vector<float>& values, size_t offset = 0) {
        for (size_t i = 0; i < values.size(); i++) ((uint16_t*)buffer.contents)[offset + i] = to_bf16(values[i]);
    }
    // Where scenario `name` keeps position p: its prompt's rows are in call c0, then one row per decode call
    std::pair<std::string, int> at_position(const std::string& name, int p) {
        const int prompt = (int)scenario(name).at("c0/ids").shape[1];
        if (p < prompt) return {"c0", p};
        return {"c" + std::to_string(p - prompt + 1), 0};
    }

    // Replays scenario A (600 tokens, then 3 decode steps) and B (2 chunks of 300) through one module of `layer`:
    // per call, each (reference key, buffer) of inputs loaded, encode(), then `output` against output_key (width
    // per row), and check_state(file, call prefix, pos + n) for the arena.
    void replay(int layer, const std::vector<std::pair<std::string, id<MTLBuffer>>>& inputs,
                const std::function<void()>& encode, id<MTLBuffer> output, const std::string& output_key, int width,
                const std::function<void(const mllm::Safetensors&, const std::string&, int)>& check_state) {
        for (const std::string name : {"A", "B"}) {
            const mllm::Safetensors& file = scenario(name);
            clear_arena();
            int pos = 0;
            // B stores only the state of its first chunk: its inputs and outputs are A's first 300 rows (causal)
            for (int call = 0; call < (name == "A" ? 4 : 2); call++) {
                const std::string at = "c" + std::to_string(call) + "/L" + std::to_string(layer) + "/";
                const bool from_a = name == "B" && call == 0;
                const mllm::Safetensors& io = from_a ? scenario("A") : file;
                const int n = name == "B" ? 300 : call ? 1 : 600;
                set_table(pos, n);
                for (const auto& [key, buffer] : inputs) put_rows(io, at + key, buffer, n);
                run(encode);
                const std::string what = name + " call " + std::to_string(call) + " (" + std::to_string(n) + " tokens)";
                std::vector<float> want_output = all(io, at + output_key);
                want_output.resize((size_t)n * width);
                check("output, " + what, bf16_values(output, (size_t)n * width), want_output);
                check_state(file, at, pos + n);
                pos += n;
            }
        }
    }

    // Gated DeltaNet of layer 0: output, conv state (bf16) and recurrent state (fp32) after every call
    void gdn() {
        const size_t offset = memory.state_offset(0), conv_count = (size_t)(model.conv_kernel - 1) * model.conv_dim();
        replay(0, {{"attn_hc/mixed", ws.normalized}}, [&] {
            ops.linear_attention_inputs(0, ws), ops.gated_delta(0, ws), ops.output_projection(0, ws);
        }, ws.projected, "attn_out", model.hidden, [&](const mllm::Safetensors& file, const std::string& at, int) {
            std::vector<float> conv(conv_count);
            for (size_t i = 0; i < conv_count; i++) conv[i] = from_bf16(((const uint16_t*)arena(0, offset))[i]);
            check("  conv state", conv, all(file, at + "state/conv"));
            const std::vector<float> want_state = all(file, at + "state/rec");
            const float* state = (const float*)arena(0, offset + memory.conv_bytes);
            check("  recurrent state", std::vector<float>(state, state + want_state.size()), want_state);
        });
    }

    // Full attention of layer 3 below indexer_budget (plain causal): output and the K/V pages of every position
    void attention() {
        const int heads = model.key_value_heads, head_dim = model.head_dim;
        replay(3, {{"attn_in", ws.normalized}}, [&] {
            ops.full_attention_inputs(3, ws), ops.sparse_attention(3, ws), ops.output_projection(3, ws);
        }, ws.projected, "attn_out", model.hidden, [&](const mllm::Safetensors& file, const std::string& at, int context) {
            for (int kv = 0; kv < 2; kv++) {
                std::vector<float> got;  // [heads, context, head_dim], as the reference's
                for (int h = 0; h < heads; h++)
                    for (int t = 0; t < context; t++) {
                        const uint16_t* row = (const uint16_t*)arena(memory.state_units + t / 32, memory.kv_offset(0, kv, h, t % 32));
                        for (int d = 0; d < head_dim; d++) got.push_back(from_bf16(row[d]));
                    }
                check(kv ? "  values" : "  keys", got, all(file, at + (kv ? "state/v" : "state/k")));
            }
        });
    }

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
    void run(const std::function<void()>& encode) { run(ws, encode); }
    void run(mllm::Workspace& workspace, const std::function<void()>& encode) {
        @autoreleasepool {
            mllm::encode_and_wait(queue, workspace, encode);
        }
    }

    // fp32 logits, the picked set (a swap with the reference's is fine only within 1e-3 of logit), their weights
    void router() {
        const int k = model.experts_per_token, experts = model.experts;
        for (int layer : {0, 3})
            for (int rows : {1, 8, 16, 32, 600}) {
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
            for (int rows : {1, 8, 16, 32, 600}) {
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

    // Layer 3's attention past the indexer budget (C: 3000 tokens, fed as 5 chunks of 600 since rows are causal, then
    // 3 decode steps): the raw indexer keys in the pages, each row's selected blocks against the reference's mask
    // (overlap; ties make a few swaps fair), and the output (cos >= 0.999: a swapped block changes it a little)
    void indexer() {
        const mllm::Safetensors& file = scenario("C");
        const int layer = 3, hidden = model.hidden, ratio = model.indexer_compress_ratio;
        const int budget = model.indexer_budget / ratio;
        clear_arena();
        int pos = 0;
        double worst_overlap = 1;
        int rows_selected = 0, rows_below = 0;
        for (int call = 0; call < 4; call++) {
            const std::string at = "c" + std::to_string(call) + "/L3/";
            const int length = call ? 1 : 3000;
            const std::vector<float> input = all(file, at + "attn_in"), output = all(file, at + "attn_out");
            const mllm::Tensor& mask_tensor = file.at(at + "sel_mask");
            const uint8_t* mask = file.data(mask_tensor);
            const int64_t mask_columns = mask_tensor.shape[3];
            for (int start = 0; start < length; start += 600) {
                const int n = std::min(600, length - start);
                set_table(pos, n);
                for (size_t i = 0; i < (size_t)n * hidden; i++)
                    ((uint16_t*)ws.normalized.contents)[i] = to_bf16(input[(size_t)start * hidden + i]);
                run([&] { ops.full_attention_inputs(layer, ws), ops.sparse_attention(layer, ws), ops.output_projection(layer, ws); });
                const std::string what = "C call " + std::to_string(call) + " rows " + std::to_string(start) + "+" +
                                         std::to_string(n);
                check("output, " + what, bf16_values(ws.projected, (size_t)n * hidden),
                      std::vector<float>(output.begin() + (size_t)start * hidden, output.begin() + (size_t)(start + n) * hidden),
                      0.999);
                for (int r = 0; r < n; r++) {
                    const int position = pos + r, blocks = (position + 1) / ratio;
                    if (blocks <= budget) continue;
                    const int32_t* picked = (const int32_t*)ws.indexer_selected.contents + (size_t)r * budget;
                    const uint8_t* mask_row = mask + (size_t)(start + r) * mask_columns;
                    int agree = 0;
                    for (int j = 0; j < budget; j++) agree += mask_row[picked[j] * ratio] != 0;
                    const double overlap = (double)agree / budget;
                    worst_overlap = std::min(worst_overlap, overlap);
                    rows_selected++, rows_below += overlap < 0.99;
                }
                pos += n;
            }
        }
        printf("  selection: %d rows past the budget, worst overlap %.4f, %d below 0.99%s\n", rows_selected, worst_overlap,
               rows_below, rows_below ? "  FAIL" : "");
        ok &= rows_selected > 900 && !rows_below;
        std::vector<float> keys;  // the raw keys of all 3003 positions [1, 1, T, 128]
        for (int t = 0; t < pos; t++) {
            const uint16_t* row = (const uint16_t*)arena(memory.state_units + t / 32, memory.indexer_offset(0, 0, t % 32));
            for (int d = 0; d < model.indexer_head_dim; d++) keys.push_back(from_bf16(row[d]));
        }
        check("raw indexer keys", keys, all(file, "c3/L3/state/idx_k"));
    }

    // Qwen4's program through layers 0 .. last (last = 0 .. 3), n-gram rows from NGram: the streams after the last
    // layer (h_out) after 600 tokens, then each of 3 decode steps (cos >= 0.999)
    void stack() {
        const mllm::Program program = mllm::program_of(model);
        const mllm::NGram ngram(model, 0);
        const mllm::Safetensors& file = scenario("A");
        const size_t width = (size_t)model.hyper_streams * model.hidden;
        for (int last = 0; last < 4; last++) {
            clear_arena();
            std::vector<int32_t> history(model.ngram_size - 1, model.eos);
            int pos = 0;
            for (int call = 0; call < 4; call++) {
                const std::string at = "c" + std::to_string(call);
                const mllm::Tensor& ids = file.at(at + "/ids");
                const int n = (int)ids.shape[1];
                set_table(pos, n);
                memcpy(ws.token_ids.contents, file.data(ids), n * sizeof(int32_t));
                std::vector<int32_t> rows((size_t)n * ngram.heads());
                ngram.rows(history, (const int32_t*)file.data(ids), n, rows.data());
                ngram.embed(rows.data(), n, (uint16_t*)ws.ngram_embedding.contents);
                run([&] {
                    for (const auto& segment : program.segments)
                        for (const mllm::Step& step : segment)
                            if (step.layer <= last && step.op != mllm::Op::mix_final_streams) mllm::encode(ops, ws, step);
                });
                check("layers 0-" + std::to_string(last) + ", call " + std::to_string(call) + " (" + std::to_string(n) +
                          " tokens)",
                      bf16_values(ws.residual, n * width), all(file, at + "/L" + std::to_string(last) + "/h_out"), 0.999);
                pos += n;
            }
        }
    }

    // The engine's workspaces (lanes.mm: the prefill lane's chunk 1024 and the decode lane's two of max_batch 16) at
    // 32k context against budget.h's workspace_estimate (at most 5% above); then the memory freezes, so every module
    // after this one checks that nothing allocates while it runs
    void workspace() {
        const size_t before = memory.allocated;
        ops.workspace(1024, 1, 32768), ops.workspace(1, 16, 32768), ops.workspace(1, 16, 32768);
        const double got = (memory.allocated - before) / 1048576.0;
        const double estimate = mllm::workspace_estimate(model, mllm::gpu_class(device.architecture.name.UTF8String),
                                                         1024, 16, 32768) / 1048576.0;
        const bool pass = estimate >= got && estimate <= got * 1.05;
        ok &= pass;
        printf("  workspaces %.1f MiB, workspace_estimate %.1f MiB%s\n", got, estimate, pass ? "" : "  FAIL");
        memory.freeze();
    }

    // The lanes on layers 0-3 (the spec cut there): the prefill lane takes A's prompt but its last token (request 0)
    // and A's first 299 tokens (request 1); the decode lane runs 6 steps, 2 in flight: request 0 from step 0, request
    // 1 joining at step 2, each first with its prompt's last token (hashed at submit), then fed on the GPU (hashed by
    // the listener), so steps 2 .. 5 mix both kinds. Each row's n-gram embedding equals the CPU's for the token its
    // request was fed, byte for byte.
    void lanes() {
        mllm::ModelSpec cut = model;
        cut.kinds.resize(4);
        const uint32_t state_units = mllm::Memory::state_units_of(cut);
        mllm::Memory lane_memory(cut, device, (2 * state_units + 64) * mllm::Memory::unit_of(cut));
        mllm::GpuOps lane_ops(lane_memory, weights);
        mllm::PrefillLane prefill(lane_ops, lane_memory, 600, 4096);
        mllm::DecodeLane decode(lane_ops, lane_memory, 8, 4096);
        lane_memory.freeze();
        const mllm::Tensor& ids = reference.at("c0/ids");
        const int32_t* a = (const int32_t*)reference.data(ids);
        const mllm::NGram ngram(model, 0);
        struct Request {
            std::vector<int> prompt;
            std::vector<uint32_t> state, pages;
            int joins, token;            // its first step; the token its next step is fed
            std::vector<int32_t> history;  // the CPU's n-gram history
        };
        std::vector<Request> requests{{std::vector<int>(a, a + ids.shape[1]), {}, {}, 0, 0, {}},
                                      {std::vector<int>(a, a + 300), {}, {}, 2, 0, {}}};
        for (size_t j = 0; j < requests.size(); j++) {
            Request& r = requests[j];
            for (uint32_t u = 0; u < state_units; u++) r.state.push_back(j * state_units + u);
            for (uint32_t p = 0; p < 32; p++) r.pages.push_back(2 * state_units + j * 32 + p);
            const int last = (int)r.prompt.size() - 1;
            prefill.submit({(int)j, std::vector<int>(r.prompt.begin(), r.prompt.end() - 1), 0, r.pages, r.state, r.prompt[last]});
            while (prefill.busy()) prefill.wait_oldest(), prefill.poll();
            r.history.assign(model.ngram_size - 1, model.eos);
            std::vector<int32_t> rows((size_t)last * ngram.heads());
            ngram.rows(r.history, r.prompt.data(), last, rows.data());
            r.token = r.prompt[last];
        }
        const int steps = 6, width = model.ple_embed_dim;
        auto active = [&](int step) {  // the requests in a step, in row order
            std::vector<int> in;
            for (size_t j = 0; j < requests.size(); j++)
                if (step >= requests[j].joins) in.push_back((int)j);
            return in;
        };
        int submitted = 0, rows_checked = 0, matched = 0, fed_and_known = 0;
        auto submit = [&] {
            const int step = submitted++;
            mllm::DecodeWork work{(uint64_t)step, {}};
            bool known = false, fed = false;
            for (int j : active(step)) {
                const Request& r = requests[j];
                const bool first = step == r.joins;
                known |= first, fed |= !first;
                work.rows.push_back({j, first ? r.token : -1, (int)r.prompt.size() - 1 + step - r.joins, r.pages, r.state, {}, -1, {}});
            }
            fed_and_known += known && fed;
            decode.submit(std::move(work));
        };
        submit(), submit();
        std::vector<int32_t> rows(ngram.heads());
        std::vector<uint16_t> want(width);
        for (int step = 0; step < steps; step++) {
            std::vector<std::pair<int, int>> finished;
            for (int tries = 0; finished.empty() && tries < 60; tries++) decode.wait_oldest(), finished = decode.poll();
            const std::vector<int> in = active(step);
            if (finished.size() != in.size()) {
                printf("  step %d never finished  FAIL\n", step);
                ok = false;
                return;
            }
            for (size_t b = 0; b < in.size(); b++) {
                Request& r = requests[in[b]];
                ngram.rows(r.history, &r.token, 1, rows.data());
                ngram.embed(rows.data(), 1, want.data());
                matched += !memcmp(decode.ngram_embedding(step) + b * width, want.data(), width * sizeof(uint16_t));
                rows_checked++;
                r.token = finished[b].second;
            }
            if (submitted < steps) submit();
        }
        printf("  decode rows whose n-gram rows match their tokens: %d of %d (%d steps mix known and fed rows)%s\n",
               matched, rows_checked, fed_and_known, matched == rows_checked && fed_and_known ? "" : "  FAIL");
        ok &= matched == rows_checked && fed_and_known > 0;
        // leave with 2 fed steps in flight: ~DecodeLane must wait for them and their listeners (they read the lane's
        // tables and the Memory, destroyed right after it)
        for (int k = 0; k < 2; k++) {  // the first with the tokens just polled, the second fed from it
            mllm::DecodeWork work{(uint64_t)submitted++, {}};
            for (size_t j = 0; j < requests.size(); j++) {
                const Request& r = requests[j];
                const int position = (int)r.prompt.size() - 1 + submitted - 1 - r.joins;
                work.rows.push_back({(int)j, k ? -1 : r.token, position, r.pages, r.state, {}, -1, {}});
            }
            decode.submit(std::move(work));
        }
    }

    // The prefix cache's resume on layers 0-3, at lane level as the engine does it (Engine::start_state): request A
    // prefills 320 tokens; B starts from a copy of A's state units (the snapshot) and A's first 10 pages (cached);
    // both then prefill the same next 280 tokens. A's and B's state (n-gram history and PLE window included) and new
    // pages (K/V and indexer keys) are equal byte for byte: nothing a request needs lives outside them.
    void cache() {
        mllm::ModelSpec cut = model;
        cut.kinds.resize(4);
        const uint32_t state_units = mllm::Memory::state_units_of(cut);
        mllm::Memory lane_memory(cut, device, (2 * state_units + 40) * mllm::Memory::unit_of(cut));
        mllm::GpuOps lane_ops(lane_memory, weights);
        mllm::PrefillLane prefill(lane_ops, lane_memory, 600, 4096);
        lane_memory.freeze();
        std::vector<uint32_t> state_a, state_b, pages_a, pages_b;
        for (uint32_t u = 0; u < state_units; u++) state_a.push_back(u), state_b.push_back(state_units + u);
        for (uint32_t p = 0; p < 19; p++) pages_a.push_back(2 * state_units + p);
        pages_b.assign(pages_a.begin(), pages_a.begin() + 10);
        for (uint32_t p = 10; p < 19; p++) pages_b.push_back(2 * state_units + 9 + p);
        const mllm::Tensor& ids = reference.at("c0/ids");
        const int32_t* tokens = (const int32_t*)reference.data(ids);
        auto run_chunk = [&](int start, int end, const std::vector<uint32_t>& pages, const std::vector<uint32_t>& state) {
            prefill.submit({0, std::vector<int>(tokens + start, tokens + end), start, pages, state, tokens[end]});
            while (prefill.busy()) prefill.wait_oldest(), prefill.poll();
        };
        const size_t unit = lane_memory.arena.unit_bytes;
        uint8_t* arena_bytes = (uint8_t*)lane_memory.arena_buffer.contents;
        run_chunk(0, 320, pages_a, state_a);
        for (uint32_t u = 0; u < state_units; u++)  // the snapshot, then the resume (Engine::copy_units)
            memcpy(arena_bytes + state_b[u] * unit, arena_bytes + state_a[u] * unit, unit);
        run_chunk(320, 600, pages_a, state_a);
        run_chunk(320, 600, pages_b, state_b);
        bool state_equal = true, pages_equal = true;
        for (uint32_t u = 0; u < state_units; u++)
            state_equal &= !memcmp(arena_bytes + state_a[u] * unit, arena_bytes + state_b[u] * unit, unit);
        for (int p = 10; p < 19; p++)
            pages_equal &= !memcmp(arena_bytes + pages_a[p] * unit, arena_bytes + pages_b[p] * unit, unit);
        const int32_t* history = (const int32_t*)(arena_bytes + lane_memory.ple_state_offset(1) + lane_memory.ple_conv_bytes);
        const bool history_right = (history[0] ^ model.eos) == tokens[598] && (history[1] ^ model.eos) == tokens[599];
        printf("  resumed vs continued: state %s, new pages %s, n-gram history %s%s\n", state_equal ? "equal" : "DIFFER",
               pages_equal ? "equal" : "DIFFER", history_right ? "= the last 2 tokens" : "WRONG",
               state_equal && pages_equal && history_right ? "" : "  FAIL");
        ok &= state_equal && pages_equal && history_right;
    }

    // Batched decode: requests at different positions in one step, each with its own state and pages. A after its 600
    // tokens; A's first 300 tokens, then its rows 300 .. 302 as decode steps (the reference's prompt rows, by
    // causality); for layer 3 also C after 3000 tokens, past the indexer budget, so dense and sparse rows share the
    // step. Each request prefills alone (chunks of 600), then 3 steps of one row per request; every row's output
    // against its own reference row. Layers 0 (Gated DeltaNet), 1 (n-gram layer) and 3 (QSA attention).
    void batch() {
        struct Module {
            int layer;
            std::vector<std::pair<std::string, id<MTLBuffer>>> inputs;
            std::function<void()> encode;
            id<MTLBuffer> output;
            std::string output_key;
            int width;
        };
        const int hidden = model.hidden, streams = model.hyper_streams * hidden;
        const Module modules[] = {
            {0, {{"attn_hc/mixed", ws.normalized}},
             [&] { ops.linear_attention_inputs(0, ws), ops.gated_delta(0, ws), ops.output_projection(0, ws); },
             ws.projected, "attn_out", hidden},
            {1, {{"ngram_emb", ws.ngram_embedding}, {"h_in", ws.residual}}, [&] { ops.ple(1, ws); }, ws.ple_out, "ple_out",
             streams},
            {3, {{"attn_in", ws.normalized}},
             [&] { ops.full_attention_inputs(3, ws), ops.sparse_attention(3, ws), ops.output_projection(3, ws); },
             ws.projected, "attn_out", hidden}};
        for (const Module& m : modules) {
            std::vector<std::pair<std::string, int>> requests{{"A", 600}, {"A", 300}};  // (scenario, prompt length)
            if (m.layer == 3) requests.push_back({"C", 3000});
            auto key = [&](const std::string& call, const std::string& name) {
                return call + "/L" + std::to_string(m.layer) + "/" + name;
            };
            clear_arena();
            std::vector<std::vector<uint32_t>> states(requests.size()), pages(requests.size());
            uint32_t next_page = memory.state_units * (uint32_t)requests.size();
            for (size_t j = 0; j < requests.size(); j++) {
                for (uint32_t u = 0; u < memory.state_units; u++) states[j].push_back(j * memory.state_units + u);
                for (int p = 0; p < (requests[j].second + 3 + 31) / 32; p++) pages[j].push_back(next_page++);
            }
            for (size_t j = 0; j < requests.size(); j++) {
                const mllm::Safetensors& file = scenario(requests[j].first);
                for (int pos = 0; pos < requests[j].second; pos += 600) {
                    const int n = std::min(600, requests[j].second - pos);
                    ws.step_table = tables.begin(step + 1, step), step++;
                    tables.write(ws.step_table, {{pos, n, pages[j], states[j]}});
                    ws.request_count = 1, ws.tokens_per_request = n;
                    for (const auto& [name, buffer] : m.inputs) put_values(buffer, rows_of(file, key("c0", name), pos, n));
                    run(m.encode);
                }
            }
            for (int k = 0; k < 3; k++) {
                std::vector<mllm::StepTables::Row> rows;
                for (size_t j = 0; j < requests.size(); j++) {
                    const int position = requests[j].second + k;
                    const auto [call, row] = at_position(requests[j].first, position);
                    rows.push_back({position, 1, pages[j], states[j]});
                    for (const auto& [name, buffer] : m.inputs) {
                        const std::vector<float> values = rows_of(scenario(requests[j].first), key(call, name), row, 1);
                        put_values(buffer, values, j * values.size());
                    }
                }
                ws.step_table = tables.begin(step + 1, step), step++;
                tables.write(ws.step_table, rows);
                ws.request_count = (int)requests.size(), ws.tokens_per_request = 1;
                run(m.encode);
                const std::vector<float> got = bf16_values(m.output, requests.size() * m.width);
                for (size_t j = 0; j < requests.size(); j++) {
                    const int position = requests[j].second + k;
                    const auto [call, row] = at_position(requests[j].first, position);
                    check("layer " + std::to_string(m.layer) + ", step " + std::to_string(k) + ", " + requests[j].first +
                              " at " + std::to_string(position),
                          std::vector<float>(got.begin() + j * m.width, got.begin() + (j + 1) * m.width),
                          rows_of(scenario(requests[j].first), key(call, m.output_key), row, 1));
                }
            }
        }
    }

    // Layer 3 in the engine's 1024-row chunks. C's prompt as 1024 + 1024 + 952 against the reference; then a 15k
    // context (C's inputs tiled; no reference that long) checked against the CPU: for the first and last rows of its
    // last chunk and one decode step, the GPU's selected blocks against the top 512 recomputed from its queries and
    // the block keys in the pages, and its attention output against the CPU's over those blocks' K/V and the row's
    // own partial block (fp64).
    void long_context() {
        const mllm::Safetensors& file = scenario("C");
        const int hidden = model.hidden, heads = model.query_heads, head_dim = model.head_dim;
        const int ratio = model.indexer_compress_ratio, budget = model.indexer_budget / ratio, D = model.indexer_head_dim;
        std::vector<uint32_t> state, pages;
        for (uint32_t u = 0; u < memory.state_units; u++) state.push_back(u);
        for (uint32_t p = 0; p < 16384 / 32; p++) pages.push_back(memory.state_units + p);
        mllm::Workspace& w = long_ws;
        auto run_chunk = [&](int pos, int n, const std::vector<float>& input) {
            w.step_table = long_tables.begin(step + 1, step), step++;
            long_tables.write(w.step_table, {{pos, n, pages, state}});
            w.request_count = 1, w.tokens_per_request = n;
            put_values(w.normalized, input);
            run(w, [&] { ops.full_attention_inputs(3, w), ops.sparse_attention(3, w), ops.output_projection(3, w); });
        };
        clear_arena();
        for (int pos = 0; pos < 3000; pos += 1024) {
            const int n = std::min(1024, 3000 - pos);
            run_chunk(pos, n, rows_of(file, "c0/L3/attn_in", pos, n));
            check("C rows " + std::to_string(pos) + "+" + std::to_string(n) + " (1024-row chunks)",
                  bf16_values(w.projected, (size_t)n * hidden), rows_of(file, "c0/L3/attn_out", pos, n));
        }

        const std::vector<float> c_input = rows_of(file, "c0/L3/attn_in", 0, 3000);
        auto tiled = [&](int pos, int n) {
            std::vector<float> rows((size_t)n * hidden);
            for (int t = 0; t < n; t++)
                std::copy_n(c_input.begin() + (size_t)((pos + t) % 3000) * hidden, hidden, rows.begin() + (size_t)t * hidden);
            return rows;
        };
        auto page_row = [&](int position, size_t offset) {  // the bf16 row at `offset` in position's page
            return (const uint16_t*)arena(pages[position / 32], offset);
        };
        // row r of the call just run (n rows from pos): the selection and the attention output against the CPU's
        auto check_row = [&](int pos, int n, int r) {
            const int position = pos + r, blocks = (position + 1) / ratio;
            const uint16_t* q = (const uint16_t*)w.indexer_queries.contents + (size_t)r * model.indexer_heads * D;
            std::vector<std::pair<float, int>> scores;
            for (int j = 0; j < blocks; j++) {
                const uint16_t* k = page_row(j * ratio + ratio - 1, memory.indexer_offset(0, 1, (j * ratio + ratio - 1) % 32));
                float score = 0;
                for (int h = 0; h < model.indexer_heads; h++) {
                    float dot = 0;
                    for (int d = 0; d < D; d++) dot += from_bf16(q[h * D + d]) * from_bf16(k[d]);
                    score += std::max(dot, 0.0f);
                }
                scores.push_back({score / std::sqrt((float)D), j});
            }
            std::partial_sort(scores.begin(), scores.begin() + budget, scores.end(), std::greater<>());
            std::set<int> want_blocks;
            for (int j = 0; j < budget; j++) want_blocks.insert(scores[j].second);
            const int32_t* picked = (const int32_t*)w.indexer_selected.contents + (size_t)r * budget;
            int agree = 0;
            bool ordered = true;
            for (int j = 0; j < budget; j++) {
                agree += want_blocks.count(picked[j]);
                ordered &= picked[j] < blocks && (j == 0 || picked[j - 1] < picked[j]);
            }
            const bool selection_ok = ordered && agree >= budget * 99 / 100;
            printf("  %-34s %d of %d blocks agree%s\n", ("position " + std::to_string(position) + " selection").c_str(), agree,
                   budget, selection_ok ? "" : ordered ? "  FAIL" : "  FAIL (unordered or out of range)");
            ok &= selection_ok;
            std::vector<int> positions;  // what the GPU attended to
            for (int j = 0; j < budget; j++)
                for (int t = 0; t < ratio; t++) positions.push_back(picked[j] * ratio + t);
            for (int t = blocks * ratio; t <= position; t++) positions.push_back(t);
            std::vector<float> want((size_t)heads * head_dim), got((size_t)heads * head_dim);
            const int per_kv = heads / model.key_value_heads;
            for (int h = 0; h < heads; h++) {
                const uint16_t* query = (const uint16_t*)w.query.contents + ((size_t)r * heads + h) * head_dim;
                std::vector<double> logits, out(head_dim, 0.0);
                for (int t : positions) {
                    const uint16_t* k = page_row(t, memory.kv_offset(0, 0, h / per_kv, t % 32));
                    double dot = 0;
                    for (int d = 0; d < head_dim; d++) dot += (double)from_bf16(query[d]) * from_bf16(k[d]);
                    logits.push_back(dot / std::sqrt((double)head_dim));
                }
                const double top = *std::max_element(logits.begin(), logits.end());
                double total = 0;
                for (size_t i = 0; i < positions.size(); i++) {
                    const double p = std::exp(logits[i] - top);
                    total += p;
                    const uint16_t* v = page_row(positions[i], memory.kv_offset(0, 1, h / per_kv, positions[i] % 32));
                    for (int d = 0; d < head_dim; d++) out[d] += p * from_bf16(v[d]);
                }
                for (int d = 0; d < head_dim; d++) {
                    want[(size_t)h * head_dim + d] = (float)(out[d] / total);
                    got[(size_t)h * head_dim + d] = from_bf16(((const uint16_t*)w.attention_heads.contents)[((size_t)h * n + r) * head_dim + d]);
                }
            }
            check("position " + std::to_string(position) + " attention", got, want);
        };
        clear_arena();
        const int context = 15 * 1024;
        for (int pos = 0; pos < context; pos += 1024) run_chunk(pos, 1024, tiled(pos, 1024));
        check_row(context - 1024, 1024, 0), check_row(context - 1024, 1024, 1023);
        run_chunk(context, 1, tiled(context, 1));
        check_row(context, 1, 0);
    }

    // The n-gram layer (layer 1) from the reference's embedding rows: its output and the conv window after every call
    void ple() {
        const int layer = model.ple_layers.at(0), width = model.hyper_streams * model.hidden;
        const size_t offset = memory.ple_state_offset(layer), rows = memory.ple_conv_bytes / ELEM / width;
        replay(layer, {{"ngram_emb", ws.ngram_embedding}, {"h_in", ws.residual}}, [&] { ops.ple(layer, ws); }, ws.ple_out,
               "ple_out", width, [&](const mllm::Safetensors& file, const std::string& at, int) {
                   std::vector<float> window(rows * width);
                   for (size_t i = 0; i < window.size(); i++) window[i] = from_bf16(((const uint16_t*)arena(0, offset))[i]);
                   check("  conv window", window, all(file, at + "state/ple_conv"));
               });
    }

    // GatedResidual of both connections (layers 0, 3) and the mixer; _inject after attention
    void hyper() {
        const int streams = model.hyper_streams, hidden = model.hidden;
        for (int layer : {0, 3})
            for (int rows : {1, 8, 16, 32, 600}) {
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
        for (int rows : {1, 8, 16, 32, 600}) {
            shape(rows);
            put("c0/L3/h_out", ws.residual, rows);
            run([&] { ops.mix_final_streams(ws); });
            check("mixer, " + std::to_string(rows) + " rows", bf16_values(ws.residual, (size_t)rows * hidden),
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
                                                                    {"experts", &Qwen4Test::experts},
                                                                    {"gdn", &Qwen4Test::gdn},
                                                                    {"attention", &Qwen4Test::attention},
                                                                    {"ple", &Qwen4Test::ple},
                                                                    {"indexer", &Qwen4Test::indexer},
                                                                    {"stack", &Qwen4Test::stack},
                                                                    {"lanes", &Qwen4Test::lanes},
                                                                    {"cache", &Qwen4Test::cache},
                                                                    {"batch", &Qwen4Test::batch},
                                                                    {"long_context", &Qwen4Test::long_context}};
    if (argc == 1 || std::string(argv[1]) == "workspace") printf("workspace\n"), test.workspace();
    for (const auto& [name, module] : modules) {
        if (argc > 1 && name != argv[1]) continue;
        printf("%s\n", name.c_str());
        (test.*module)();
    }
    printf(test.ok ? "PASS\n" : "FAIL\n");
    return test.ok ? 0 : 1;
}
