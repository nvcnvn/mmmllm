// Qwen4 whole-model accuracy (docs/target-qwen4.md group 7): all 40 layers through the engine's own lanes
// (PrefillLane in 512-token chunks, as the CLI's GPU prefill; DecodeLane with its n-gram handoff), teacher-forced on
// py/dump_qwen4_fp32.py's sequences, each position's lm_head scores against the fp32 forward's top-64 + logsumexp.
// Bars (item 0.4): over a run's checked positions, mean KL(fp32 || ours) over the top-64 + a rest bucket <= 1.3x mlx-lm
// bf16's over the same positions, and top-1 (our argmax == fp32's) >= mlx-lm bf16's - 0.01.
// Runs: B = 1 decode of every position of chat0..2 and p1024; prefill to k then decode position k (every k of chat0..2,
// every 16th of p1024); long4k prefilled, its last 64 positions decoded (past indexer_budget: the indexer selects);
// B = 8 decode (chat0..2, p1024 twice each, rows at staggered positions). Heavy: loads the 35B (res run + the heavy lock). Skips when the checkpoint or the dump isn't
// there.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "gpu.h"
#include "lanes.h"
#include "safetensors.h"

static const char* MODEL = "mlx-community/Qwen4-35B-A3B-4bit";
static const int CHUNK = 512, MAX_ROWS = 8, MAX_CONTEXT = 4096, TAIL = 64;

static float bf16(uint16_t bits) {
    uint32_t widened = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &widened, 4);
    return value;
}

struct Sequence {
    std::string name;
    const int32_t *tokens, *ids;
    const float *logits, *lse, *bf16_kl64;
    const uint8_t* bf16_top1;
    int length;
};

// one run's totals: ours, and mlx-lm bf16's over the same positions
struct Tally {
    double kl = 0, kl_max = 0, bf16_kl = 0;
    int positions = 0, top1 = 0, bf16_top1 = 0;
    std::map<int, std::pair<double, bool>> at;  // position -> (KL, top-1 right)
    void add(const Tally& t) {
        kl += t.kl, kl_max = std::fmax(kl_max, t.kl_max), bf16_kl += t.bf16_kl;
        positions += t.positions, top1 += t.top1, bf16_top1 += t.bf16_top1;
    }
    void print(const char* what) const {
        printf("  %-30s %5d pos  KL %.3e (bf16 %.3e, x%.2f) max %.2f  top-1 %.3f (bf16 %.3f)\n", what, positions,
               kl / positions, bf16_kl / positions, kl / bf16_kl, kl_max, (double)top1 / positions,
               (double)bf16_top1 / positions);
    }
};

// scores: one row's [vocab] bf16, the prediction after seq.tokens[position]
static void check(const uint16_t* scores, int vocab, const Sequence& seq, int position, Tally& tally) {
    double highest = -INFINITY, sum = 0;
    int highest_token = 0;
    for (int t = 0; t < vocab; t++)
        if (bf16(scores[t]) > highest) highest = bf16(scores[t]), highest_token = t;
    for (int t = 0; t < vocab; t++) sum += std::exp((double)bf16(scores[t]) - highest);
    const double our_lse = highest + std::log(sum), reference_lse = seq.lse[position];
    double kl = 0, reference_mass = 0, our_mass = 0;
    for (int k = 0; k < 64; k++) {
        const int token = seq.ids[position * 64 + k];
        const double reference_log_p = seq.logits[position * 64 + k] - reference_lse;
        const double our_log_p = bf16(scores[token]) - our_lse;
        kl += std::exp(reference_log_p) * (reference_log_p - our_log_p);
        reference_mass += std::exp(reference_log_p), our_mass += std::exp(our_log_p);
    }
    const double reference_rest = std::fmax(1 - reference_mass, 1e-30), our_rest = std::fmax(1 - our_mass, 1e-30);
    kl += reference_rest * std::log(reference_rest / our_rest);
    tally.at[position] = {kl, highest_token == seq.ids[position * 64]};
    tally.kl += kl, tally.kl_max = std::fmax(tally.kl_max, kl), tally.positions++;
    tally.top1 += highest_token == seq.ids[position * 64];
    tally.bf16_kl += seq.bf16_kl64[position], tally.bf16_top1 += seq.bf16_top1[position];
}

struct ModelTest {
    const mllm::ModelSpec& model;
    mllm::Memory& memory;
    mllm::PrefillLane& prefill;
    mllm::DecodeLane& decode;
    std::vector<Sequence>& sequences;
    uint32_t pages_per_row, state_units;
    uint64_t step = 0;
    bool ok = true;
    std::vector<Tally> decoded;  // one_request's, per sequence

    // row slot r's pages and state units, zeroed (a fresh request)
    std::pair<std::vector<uint32_t>, std::vector<uint32_t>> slot(int r) {
        std::vector<uint32_t> pages, state;
        const uint32_t first = r * (pages_per_row + state_units);
        for (uint32_t p = 0; p < pages_per_row; p++) pages.push_back(first + p);
        for (uint32_t u = 0; u < state_units; u++) state.push_back(first + pages_per_row + u);
        const size_t unit = memory.arena.unit_bytes;
        memset((uint8_t*)memory.arena_buffer.contents + first * unit, 0, (pages_per_row + state_units) * unit);
        return {pages, state};
    }

    struct Row {
        int sequence, slot, position, end;  // decodes positions position .. end - 1
        std::vector<uint32_t> pages, state;
    };

    // Decodes the rows teacher-forced, one step in flight; a row joins at step `joins` (from now) and leaves at its end
    void decode_rows(std::vector<Row> rows, const std::vector<int>& joins, std::vector<Tally>& tallies) {
        for (int k = 0;; k++) {
            mllm::DecodeWork work{step, {}};
            std::vector<int> in;
            for (size_t r = 0; r < rows.size(); r++)
                if (k >= joins[r] && rows[r].position < rows[r].end) {
                    in.push_back((int)r);
                    const Sequence& seq = sequences[rows[r].sequence];
                    work.rows.push_back({(int)r, seq.tokens[rows[r].position], rows[r].position, rows[r].pages, rows[r].state, {}, -1, {}});
                }
            if (in.empty()) {
                bool left = false;
                for (size_t r = 0; r < rows.size(); r++) left |= k < joins[r];
                if (!left) return;
                continue;
            }
            decode.submit(std::move(work));
            std::vector<std::pair<int, int>> finished;
            for (int tries = 0; finished.empty() && tries < 120; tries++) decode.wait_oldest(), finished = decode.poll();
            if (finished.size() != in.size()) {
                printf("  step %llu never finished  FAIL\n", (unsigned long long)step);
                ok = false;
                return;
            }
            const uint16_t* scores = decode.next_token_scores(step);
            for (size_t b = 0; b < in.size(); b++) {
                Row& row = rows[in[b]];
                check(scores + b * (size_t)model.vocab_size, model.vocab_size, sequences[row.sequence], row.position,
                      tallies[row.sequence]);
                row.position++;
            }
            step++;
        }
    }

    // prefill tokens [0, end) in CHUNK-token chunks
    void prefill_to(const Sequence& seq, int end, const std::vector<uint32_t>& pages, const std::vector<uint32_t>& state) {
        for (int start = 0; start < end; start += CHUNK) {
            const int stop = std::min(end, start + CHUNK);
            prefill.submit({0, std::vector<int>(seq.tokens + start, seq.tokens + stop), start, pages, state, seq.tokens[stop]});
            while (prefill.busy()) prefill.wait_oldest(), prefill.poll();
        }
    }

    void bars(const char* run, const std::vector<Tally>& tallies) {
        Tally all;
        for (size_t s = 0; s < sequences.size(); s++)
            if (tallies[s].positions) tallies[s].print(sequences[s].name.c_str()), all.add(tallies[s]);
        const bool pass = all.kl <= 1.3 * all.bf16_kl && all.top1 >= all.bf16_top1 - 0.01 * all.positions;
        all.print((std::string(run) + (pass ? "" : "  FAIL")).c_str());
        ok &= pass;
    }

    void one_request() {
        printf("B = 1, every position decoded\n");
        std::vector<Tally> tallies(sequences.size());
        for (size_t s = 0; s < sequences.size(); s++) {
            if (sequences[s].name == "long4k") continue;
            auto [pages, state] = slot(0);
            decode_rows({{(int)s, 0, 0, sequences[s].length, pages, state}}, {0}, tallies);
        }
        bars("B = 1", tallies);
        decoded = tallies;
    }

    // long4k: past indexer_budget, so the indexer selects (split_points covers the rest: 64 positions are too few for
    // a top-1 bar of 0.01)
    void long_prefill() {
        printf("long4k: prefill (512-token chunks), then the last %d positions decoded\n", TAIL);
        std::vector<Tally> tallies(sequences.size());
        {
            const size_t s = 4;
            const Sequence& seq = sequences[s];
            auto [pages, state] = slot(0);
            prefill_to(seq, seq.length - TAIL, pages, state);
            decode_rows({{(int)s, 0, seq.length - TAIL, seq.length, pages, state}}, {0}, tallies);
        }
        bars("long4k prefill + decode", tallies);
    }

    // prefill to k, then decode position k alone: every k of chat0..2, every 16th of p1024. Pooled against the same
    // positions decoded from 0 (one_request): the prefill path's state, with the statistical power the 64-position
    // tails lack
    void split_points() {
        printf("prefill to k, then position k decoded\n");
        std::vector<Tally> tallies(sequences.size());
        Tally ours, from_zero;
        for (size_t s = 0; s < 4; s++) {
            const Sequence& seq = sequences[s];
            for (int k = 1; k < seq.length; k += seq.name == "p1024" ? 16 : 1) {
                auto [pages, state] = slot(0);
                prefill_to(seq, k, pages, state);
                decode_rows({{(int)s, 0, k, k + 1, pages, state}}, {0}, tallies);
                const auto& [kl, right] = decoded[s].at.at(k);
                from_zero.kl += kl, from_zero.top1 += right, from_zero.positions++;
                from_zero.bf16_kl += seq.bf16_kl64[k], from_zero.bf16_top1 += seq.bf16_top1[k];
            }
        }
        bars("split points", tallies);
        from_zero.print("the same, decoded from 0");
    }

    void eight_requests() {
        printf("B = 8, every position decoded, rows joining at staggered steps\n");
        std::vector<Tally> tallies(sequences.size());
        std::vector<Row> rows;
        std::vector<int> joins;
        for (int r = 0; r < MAX_ROWS; r++) {
            const int s = r % 4;  // chat0..2, p1024
            auto [pages, state] = slot(r);
            rows.push_back({s, r, 0, sequences[s].length, pages, state});
            joins.push_back(r * 7);
        }
        decode_rows(rows, joins, tallies);
        bars("B = 8", tallies);
    }
};

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";  // b1, split (runs b1 first), long, b8; none: all
    mllm::ModelSpec model;
    try {
        model = mllm::spec::load(MODEL);
    } catch (const std::runtime_error& error) {
        printf("skipped: %s\n", error.what());
        return 0;
    }
    const std::string path = mllm::spec::cache_dir() + "/golden/qwen4-modules/fp32_ref.safetensors";
    if (!std::filesystem::exists(path)) {
        printf("skipped: no %s (py/dump_qwen4_fp32.py)\n", path.c_str());
        return 0;
    }
    mllm::Safetensors reference(path);
    std::vector<Sequence> sequences;
    for (const char* name : {"chat0", "chat1", "chat2", "p1024", "long4k"}) {
        auto data = [&](const char* field) { return reference.data(reference.at(std::string(name) + "/" + field)); };
        sequences.push_back({name, (const int32_t*)data("tokens"), (const int32_t*)data("ids"), (const float*)data("logits"),
                             (const float*)data("lse"), (const float*)data("bf16_kl64"), (const uint8_t*)data("bf16_top1"),
                             (int)reference.at(std::string(name) + "/tokens").shape[0]});
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    mllm::Weights weights(model.path, device);
    mllm::Memory memory(model, device, mllm::Memory::arena_for(model, MAX_ROWS, MAX_CONTEXT));
    mllm::GpuOps ops(memory, weights);
    mllm::PrefillLane prefill(ops, memory, CHUNK, MAX_CONTEXT);
    mllm::DecodeLane decode(ops, memory, MAX_ROWS, MAX_CONTEXT);
    memory.freeze();
    ModelTest test{model, memory, prefill, decode, sequences, memory.units_for(MAX_CONTEXT),
                   mllm::Memory::state_units_of(model), 0, true, {}};
    if (only.empty() || only == "b1" || only == "split") test.one_request();
    if (only.empty() || only == "split") test.split_points();
    if (only.empty() || only == "long") test.long_prefill();
    if (only.empty() || only == "b8") test.eight_requests();
    printf(test.ok ? "PASS\n" : "FAIL\n");
    return test.ok ? 0 : 1;
}
