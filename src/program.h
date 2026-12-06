// What a model runs, step by step: the scheduler's per-model part, and the only code that branches on the model.
// program_of(spec) lists each layer's steps; the lanes walk the list (lanes.mm): the GPU lanes encode every step with
// encode(), the ANE lane hands each run of weight-only steps to one Core ML block. GpuOps has one op per step kind and
// never asks which model it runs. docs/models.md: which subsystems the models around have and how they'd map here.
#pragma once
#include <vector>

#include "gpu.h"

namespace mllm {

enum class Op {
    // weights: multiplies by the model's weights, norms, residual adds; no arena. The ANE may run these.
    embed,                    // token_ids -> residual (GPU even beside the ANE: a table lookup)
    full_attention_inputs,    // attention_norm, q | gate, k, v projections, q / k norms
    linear_attention_inputs,  // attention_norm, qkv, z, b, a projections
    attention_output,         // o_proj / out_proj, residual + it
    dense_mlp,                // feed_forward_norm, SwiGLU, residual + it
    final_norm,
    embed_streams,            // token_ids -> the embedding in every hyper-connection stream of residual
    attention_hyper_mix,      // residual's streams -> normalized (the attention's input) and its inject
    mlp_hyper_mix,            // ... the MoE's input and its inject
    output_projection,        // o_proj / out_proj alone -> projected
    attention_inject,         // residual's streams += projected * the attention's inject
    mlp_inject,               // ... the MoE's
    route,                    // router logits (fp32), top-k experts and their weights
    experts,                  // the routed experts' SwiGLU, weighted, plus the gated shared expert -> projected
    mix_final_streams,        // the streams -> residual [rows, hidden], for the LM head
    // arena: reads and writes K/V pages or recurrent state. Always the GPU.
    full_attention,  // RoPE, K/V into pages, attention, * sigmoid(gate)
    sparse_attention,  // full_attention over the QSA indexer's top blocks (its keys into the pages too)
    gated_delta,     // short conv, gated delta rule, gated RMSNorm
    ple,             // the n-gram layer: ngram_embedding (the CPU's) gated into every stream, short conv in the state
};

struct Step {
    Op op;
    int layer;
};

// Segment i: what runs from after layer i - 1's arena step to layer i's arena step, it included (Python's dense(i)
// then attn(i), the golden trace's units). Segment n_layers: the rest of the last layer and the final norm.
struct Program {
    std::vector<std::vector<Step>> segments;
};

Program program_of(const ModelSpec& spec);
bool touches_arena(Op op);

void encode(GpuOps& ops, Workspace& ws, const Step& step);
// segments first .. end - 1, every step
void encode_segments(GpuOps& ops, Workspace& ws, const Program& program, int first, int end);
// segment i's steps that don't touch the arena (Python's dense(i)) / that do (attn(i))
void encode_weight_steps(GpuOps& ops, Workspace& ws, const Program& program, int i);
void encode_arena_steps(GpuOps& ops, Workspace& ws, const Program& program, int i);

}  // namespace mllm
