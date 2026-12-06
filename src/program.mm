#include "program.h"

#include <stdexcept>

namespace mllm {

// Qwen3.5 / 3.6, every layer:
//   residual -> norm -> mixer (full attention every 4th layer, Gated DeltaNet otherwise) -> + residual
//            -> norm -> SwiGLU -> + residual
static Program qwen3_5(const ModelSpec& spec) {
    const int n = spec.n_layers();
    Program program{std::vector<std::vector<Step>>(n + 1)};
    auto& segments = program.segments;
    segments[0].push_back({Op::embed, 0});
    for (int i = 0; i < n; i++) {
        const bool full = spec.kinds[i] == "full";
        segments[i].push_back({full ? Op::full_attention_inputs : Op::linear_attention_inputs, i});
        segments[i].push_back({full ? Op::full_attention : Op::gated_delta, i});
        segments[i + 1].push_back({Op::attention_output, i});
        segments[i + 1].push_back({Op::dense_mlp, i});
    }
    segments[n].push_back({Op::final_norm, n});
    return program;
}

// Qwen4, every layer (residual = 4 streams of hidden, mixed in and injected back around each block):
//   [layer 1: + n-gram layer] -> mix -> mixer (full attention with QSA every 4th layer, Gated DeltaNet otherwise)
//   -> inject -> mix -> MoE (router, 8 of 256 experts + shared expert) -> inject; at the end the streams mix into one
static Program qwen4(const ModelSpec& spec) {
    const int n = spec.n_layers();
    Program program{std::vector<std::vector<Step>>(n + 1)};
    auto& segments = program.segments;
    segments[0].push_back({Op::embed_streams, 0});
    for (int i = 0; i < n; i++) {
        const bool full = spec.kinds[i] == "full";
        for (int layer : spec.ple_layers)
            if (layer == i) segments[i].push_back({Op::ple, i});
        segments[i].push_back({Op::attention_hyper_mix, i});
        segments[i].push_back({full ? Op::full_attention_inputs : Op::linear_attention_inputs, i});
        segments[i].push_back({full ? Op::sparse_attention : Op::gated_delta, i});
        for (Op op : {Op::output_projection, Op::attention_inject, Op::mlp_hyper_mix, Op::route, Op::experts, Op::mlp_inject})
            segments[i + 1].push_back({op, i});
    }
    segments[n].push_back({Op::mix_final_streams, n});
    return program;
}

Program program_of(const ModelSpec& spec) {
    if (spec.family == "qwen3_5") return qwen3_5(spec);
    if (spec.family == "qwen4") return qwen4(spec);
    throw std::runtime_error(spec.family + " isn't supported yet (docs/target-qwen4.md)");
}

bool touches_arena(Op op) {
    return op == Op::full_attention || op == Op::sparse_attention || op == Op::gated_delta || op == Op::ple;
}

void encode(GpuOps& ops, Workspace& ws, const Step& step) {
    switch (step.op) {
        case Op::embed: return ops.embed(ws);
        case Op::full_attention_inputs: return ops.full_attention_inputs(step.layer, ws);
        case Op::linear_attention_inputs: return ops.linear_attention_inputs(step.layer, ws);
        case Op::attention_output: return ops.attention_output(step.layer, ws);
        case Op::dense_mlp: return ops.dense_mlp(step.layer, ws);
        case Op::final_norm: return ops.final_norm(ws);
        case Op::full_attention: return ops.full_attention(step.layer, ws);
        case Op::sparse_attention: return ops.sparse_attention(step.layer, ws);
        case Op::gated_delta: return ops.gated_delta(step.layer, ws);
        case Op::embed_streams: return ops.embed_streams(ws);
        case Op::attention_hyper_mix: return ops.hyper_mix(step.layer, false, ws);
        case Op::mlp_hyper_mix: return ops.hyper_mix(step.layer, true, ws);
        case Op::output_projection: return ops.output_projection(step.layer, ws);
        case Op::attention_inject: return ops.hyper_inject(false, ws);
        case Op::mlp_inject: return ops.hyper_inject(true, ws);
        case Op::route: return ops.route(step.layer, ws);
        case Op::experts: return ops.experts(step.layer, ws);
        case Op::mix_final_streams: return ops.mix_final_streams(ws);
        case Op::ple: return ops.ple(step.layer, ws);
    }
}

void encode_segments(GpuOps& ops, Workspace& ws, const Program& program, int first, int end) {
    for (int i = first; i < end; i++)
        for (const Step& step : program.segments[i]) encode(ops, ws, step);
}

void encode_weight_steps(GpuOps& ops, Workspace& ws, const Program& program, int i) {
    for (const Step& step : program.segments[i])
        if (!touches_arena(step.op)) encode(ops, ws, step);
}

void encode_arena_steps(GpuOps& ops, Workspace& ws, const Program& program, int i) {
    for (const Step& step : program.segments[i])
        if (touches_arena(step.op)) encode(ops, ws, step);
}

}  // namespace mllm
