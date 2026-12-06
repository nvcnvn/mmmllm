// Qwen4 module checks (docs/target-qwen4.md group 3): each GpuOps op alone, with the real layer weights, on
// py/dump_qwen4_ref.py's fp32 inputs (rounded to bf16), against its fp32 outputs: cos >= 0.9999 unless a check says
// otherwise. Rows: 1 (decode), 8 (a decode batch) and 600 (one prefill chunk), the prompt's first rows.
// `test_qwen4 [module]` runs one module (hyper, router, experts, gdn, attention, ple, indexer, stack, lanes, cache, workspace); none: all. Skips when the checkpoint or the dumps aren't there.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>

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
    uint64_t step = 0;
    bool ok = true;

    Qwen4Test(const mllm::ModelSpec& spec, id<MTLDevice> gpu, const std::string& dumps)
        : model(spec), device(gpu), weights(spec.path, gpu), memory(spec, gpu, 256 * mllm::Memory::unit_of(spec)),
          ops(memory, weights), ws(ops.workspace(600, 8, 4096)), queue([gpu newCommandQueue]),
          reference(dumps + "/A.safetensors"), tables(memory.step_tables(8, 4096)), dumps(dumps) {}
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

    // The lanes on layers 0-3 (the spec cut there): the prefill lane takes A's prompt but its last token, the decode
    // lane that token and then 5 steps fed on the GPU, 2 in flight. Each step's n-gram embedding equals the CPU's for
    // the token the step before chose (the listener's handoff), byte for byte.
    void lanes() {
        mllm::ModelSpec cut = model;
        cut.kinds.resize(4);
        mllm::Memory lane_memory(cut, device, (mllm::Memory::state_units_of(cut) + 32) * mllm::Memory::unit_of(cut));
        mllm::GpuOps lane_ops(lane_memory, weights);
        mllm::PrefillLane prefill(lane_ops, lane_memory, 600, 4096);
        mllm::DecodeLane decode(lane_ops, lane_memory, 8, 4096);
        lane_memory.freeze();
        std::vector<uint32_t> state, pages;
        for (uint32_t u = 0; u < lane_memory.state_units; u++) state.push_back(u);
        for (uint32_t p = 0; p < 32; p++) pages.push_back(lane_memory.state_units + p);
        const mllm::Tensor& ids = reference.at("c0/ids");
        const std::vector<int> prompt((const int32_t*)reference.data(ids), (const int32_t*)reference.data(ids) + ids.shape[1]);
        const int last = (int)prompt.size() - 1;
        prefill.submit({0, std::vector<int>(prompt.begin(), prompt.end() - 1), 0, pages, state, prompt[last]});
        while (prefill.busy()) prefill.wait_oldest(), prefill.poll();

        const mllm::NGram ngram(model, 0);
        std::vector<int32_t> history(model.ngram_size - 1, model.eos), rows(ngram.heads());
        std::vector<int32_t> rows_all((size_t)last * ngram.heads());
        ngram.rows(history, prompt.data(), last, rows_all.data());
        std::vector<uint16_t> want(model.ple_embed_dim);
        int token = prompt[last], matched = 0;
        const int steps = 6;
        uint64_t submitted = 0;  // steps 0, 1, ...: step 0 has the prompt's last token, the rest are fed
        auto submit = [&] {
            const int step = (int)submitted++;
            decode.submit({(uint64_t)step, {{0, step ? -1 : token, last + step, pages, state, {}, -1, {}}}});
        };
        submit(), submit();
        for (uint64_t step = 0; step < steps; step++) {
            std::vector<std::pair<int, int>> finished;
            for (int tries = 0; finished.empty() && tries < 60; tries++) decode.wait_oldest(), finished = decode.poll();
            if (finished.size() != 1) {
                printf("  step %llu never finished  FAIL\n", step);
                ok = false;
                return;
            }
            ngram.rows(history, &token, 1, rows.data());
            ngram.embed(rows.data(), 1, want.data());
            matched += !memcmp(decode.ngram_embedding(step), want.data(), want.size() * sizeof(uint16_t));
            token = finished[0].second;  // what the next step was fed
            if (submitted < steps) submit();
        }
        printf("  decode steps whose n-gram rows match the chosen tokens: %d of %d%s\n", matched, steps,
               matched == steps ? "" : "  FAIL");
        ok &= matched == steps;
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
                                                                    {"cache", &Qwen4Test::cache}};
    if (argc == 1 || std::string(argv[1]) == "workspace") printf("workspace\n"), test.workspace();
    for (const auto& [name, module] : modules) {
        if (argc > 1 && name != argv[1]) continue;
        printf("%s\n", name.c_str());
        (test.*module)();
    }
    printf(test.ok ? "PASS\n" : "FAIL\n");
    return test.ok ? 0 : 1;
}
