#include "gpu.h"

#include "mlx/mlx/backend/metal/kernels/steel/gemm/params.h"

#include <mach-o/dyld.h>
#include <mach-o/getsect.h>

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace mllm {

// ponytail: Qwen3.5's RoPE (mlx-lm nn.RoPE(64, traditional=False, base=1e7); mrope is a no-op for text). spec.py has
// no rope fields yet; add them when a model differs.
constexpr int ROTATED_DIMS = 64;        // the first 64 numbers of each head rotate by position
constexpr float ROTATION_BASE = 1e7f;  // RoPE's theta
// MLX's has_fused_kernel: the fused attention kernel (sdpa_vector) only while queries <= 8 and
// queries x heads_per_key_value <= 32 (27B, 6 query heads per key_value head: queries <= 5), else the unfused fallback
static bool fused_attention_fits(int queries, int heads_per_key_value) {
    return queries <= 8 && queries * heads_per_key_value <= 32;
}

// attention.metal KVLayout: where a full layer's keys / values sit in the arena's pages
struct KeyValueLayout {
    uint64_t unit_elements;  // bf16 elements per arena unit
    int page_tokens, key_value_heads, full_layer;
};

static std::runtime_error error(const std::string& what, NSError* err) {
    return std::runtime_error(what + (err ? std::string(": ") + err.localizedDescription.UTF8String : ""));
}

static void set_buffer(id<MTLComputeCommandEncoder> encoder, Buf buffer, int index) {
    [encoder setBuffer:buffer.buffer offset:buffer.offset atIndex:index];
}
template <class T>
static void set_value(id<MTLComputeCommandEncoder> encoder, T value, int index) {
    [encoder setBytes:&value length:sizeof(T) atIndex:index];
}

id<MTLComputePipelineState> GpuOps::pipeline(NSString* name, MTLFunctionConstantValues* constants) {
    NSError* err = nil;
    id<MTLFunction> function = constants ? [library newFunctionWithName:name constantValues:constants error:&err]
                                         : [library newFunctionWithName:name];
    if (!function) throw error(std::string("no kernel ") + name.UTF8String + " in " + METALLIB, err);
    id<MTLComputePipelineState> kernel = [device newComputePipelineStateWithFunction:function error:&err];
    if (!kernel) throw error(std::string("pipeline ") + name.UTF8String, err);
    return kernel;
}

// bool function constants (index, value)
id<MTLComputePipelineState> GpuOps::pipeline(NSString* name, std::initializer_list<std::pair<int, bool>> constants) {
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    for (auto [index, value] : constants) [values setConstantValue:&value type:MTLDataTypeBool atIndex:index];
    return pipeline(name, values);
}

// A tensor of the model file as a kernel binding
static Buf tensor(const Weights& weights, const std::string& name) {
    auto view = weights[name];
    return Buf{view.buffer, view.offset};
}

static QuantizedWeights quantized_weights(const Weights& weights, const std::string& prefix) {
    auto packed = weights[prefix + ".weight"];
    auto scales = weights[prefix + ".scales"];
    QuantizedWeights result{tensor(weights, prefix + ".weight"), tensor(weights, prefix + ".scales"),
                            tensor(weights, prefix + ".biases"), (int)packed.t.shape[0], (int)packed.t.shape[1] * 8};
    if (packed.t.dtype != "U32" || scales.t.dtype != "BF16" || scales.t.shape[1] * 64 != result.in_size)
        throw std::runtime_error(prefix + ": not 4-bit affine, group 64, bf16");
    return result;
}

// The merged weights: the weights cache keeps each chain's parts back to back (memory.h MERGED), so the merged
// multiply is a view starting at the first part.
static QuantizedWeights merged_weights(std::initializer_list<QuantizedWeights*> parts) {
    const QuantizedWeights& first = **parts.begin();
    QuantizedWeights merged{.packed = first.packed, .scales = first.scales, .biases = first.biases, .in_size = first.in_size};
    for (QuantizedWeights* part : parts) {
        const size_t packed_row = merged.in_size / 2, scales_row = merged.in_size / 64 * ELEM;
        for (auto [whole, piece, row_bytes] : {std::tuple{&merged.packed, &part->packed, packed_row},
                                               {&merged.scales, &part->scales, scales_row},
                                               {&merged.biases, &part->biases, scales_row}}) {
            if (part->in_size != merged.in_size || piece->buffer != whole->buffer ||
                piece->offset != whole->offset + merged.out_size * row_bytes)
                throw std::runtime_error("GpuOps: merged projection parts not adjacent in the weights cache");
        }
        merged.out_size += part->out_size;
    }
    return merged;
}

GpuOps::GpuOps(Memory& mem, const Weights& weights) : spec(mem.spec), mem(mem), device(mem.device) {
    // MLX picks kernels and tile sizes by GPU generation and size (gpu_rules.h); $MLX_METAL_GPU_ARCH overrides the
    // name as in MLX, so both engines can be run with another chip's rules on this one.
    const char* arch_override = getenv("MLX_METAL_GPU_ARCH");
    const std::string arch = arch_override && *arch_override ? arch_override : device.architecture.name.UTF8String;
    if (std::string why = gpu_unsupported(arch); !why.empty()) throw std::runtime_error("GpuOps: " + why);
    gpu = gpu_class(arch);
    two_pass_from = two_pass_from_keys(gpu, spec.key_value_heads < spec.query_heads);

    NSError* err = nil;
    unsigned long embedded_size = 0;  // build/mllm carries the metallib in a section (Makefile); other binaries load the file
    const uint8_t* embedded =
        getsectiondata((const mach_header_64*)_dyld_get_image_header(0), "__TEXT", "__metallib", &embedded_size);
    library = embedded ? [device newLibraryWithData:dispatch_data_create(embedded, embedded_size, nullptr, ^{}) error:&err]
                       : [device newLibraryWithURL:[NSURL fileURLWithPath:@METALLIB] error:&err];
    if (!library) throw error(std::string("cannot load ") + METALLIB, err);
    load_kernels();

    // What the files hold, not which model: Qwen3.5's tensors are under language_model., Qwen4's at the top level
    const std::string top = weights.st.tensors.count("language_model.model.embed_tokens.weight") ? "language_model." : "",
                      model = top + "model.";
    embed_tokens = quantized_weights(weights, model + "embed_tokens");
    lm = weights.st.tensors.count(top + "lm_head.weight") ? quantized_weights(weights, top + "lm_head") : embed_tokens;
    if (weights.st.tensors.count(model + "norm.weight")) final_norm_weight = tensor(weights, model + "norm.weight");
    if (weights.st.tensors.count(model + "hyper_connection_mixer.hc_norm.weight"))
        mixer = hyper_connection(weights, model + "hyper_connection_mixer.");
    for (int i = 0, full_layers_so_far = 0; i < spec.n_layers(); i++) {
        const bool linear = spec.kinds[i] == "linear";
        layers.push_back(load_layer(weights, model + "layers." + std::to_string(i) + ".", linear));
        if (!linear) layers.back().full_index = full_layers_so_far++;
    }
    if (spec.mtp) {  // tools/spec/mtp.py's names (HF's): its layer's keys / values after the model's full layers
        mtp_layer = load_layer(weights, "mtp.layers.0.", false);
        mtp_layer.full_index = (int)spec.full_layers().size();
        mtp_fc = quantized_weights(weights, "mtp.fc");
        mtp_norm_embedding = tensor(weights, "mtp.pre_fc_norm_embedding.weight");
        mtp_norm_hidden = tensor(weights, "mtp.pre_fc_norm_hidden.weight");
        mtp_norm = tensor(weights, "mtp.norm.weight");
    }
    auto merge = [](Layer& layer) {
        if (layer.is_linear)
            layer.merged_linear_projections =
                merged_weights({&layer.query_key_value_projection, &layer.output_gate_projection,
                                &layer.update_rate_projection, &layer.decay_projection});
        else
            layer.merged_query_key_value =
                merged_weights({&layer.query_projection, &layer.key_projection, &layer.value_projection});
        if (layer.feed_forward_gate.out_size)
            layer.merged_gate_up = merged_weights({&layer.feed_forward_gate, &layer.feed_forward_up});
    };
    for (Layer& layer : layers) merge(layer);
    if (spec.mtp) merge(mtp_layer);

    one_bf16 = mem.buffer(ELEM);
    *(uint16_t*)one_bf16.contents = 0x3F80;  // bf16 1.0
}

// Every kernel, by its name in the metallib (MLX's names, or ours from src/kernels).
void GpuOps::load_kernels() {
    multiply_one_row = pipeline(@"affine_qmv_fast_bfloat16_t_gs_64_b_4_batch_0_pr_0_hgs_0_r_4");
    for (int rows = 2; rows <= 5; rows++)
        multiply_few_rows[rows] =
            pipeline([NSString stringWithFormat:@"affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_%d_kl_8_batch_0", rows]);
    for (int aligned = 0; aligned < 2; aligned++) {
        NSString* name = aligned ? @"true" : @"false";
        multiply_split_inner[aligned] =
            pipeline([NSString stringWithFormat:@"affine_qmm_t_splitk_bfloat16_t_gs_64_b_4_alN_%@", name]);
        multiply_tiles_32[aligned] =
            pipeline([NSString stringWithFormat:@"affine_qmm_t_bfloat16_t_gs_64_b_4_alN_%@_batch_0", name]);
        multiply_tiles_64[aligned] = pipeline([NSString stringWithFormat:@"qmm_t_64_alN_%@", name]);
    }
    sum_splits = pipeline(@"steel_gemm_splitk_accum_bfloat16_float32");
    for (int sixteen_rows = 0; sixteen_rows < 2; sixteen_rows++)
        for (int split = 0; split < 2; split++)
            multiply_decode_rows[sixteen_rows][split] = pipeline(
                [NSString stringWithFormat:@"qmm_t_decode_%d_%@", sixteen_rows ? 16 : 8, split ? @"float" : @"bf16"]);
    embed_kernel = pipeline(@"embed");
    normalize_kernel = pipeline(@"rmsbfloat16");
    normalize_wide_kernel = pipeline(@"rms_loopedbfloat16");
    add_kernel = pipeline(@"add");
    activate_gate_kernel = pipeline(@"swiglu");
    // the gated RMSNorm's activation (output_gate_type): silu (Qwen3.5) or sigmoid (Qwen4)
    if (spec.output_gate != "silu" && spec.output_gate != "sigmoid")
        throw std::runtime_error("GpuOps: output_gate_type " + spec.output_gate + " not supported");
    activate_gate_precise_kernel = pipeline(spec.output_gate == "sigmoid" ? @"precise_sigmoid_gate" : @"precise_swiglu");
    split_query_gate_kernel = pipeline(@"split_q_gate");
    concat_rows_kernel = pipeline(@"concat_rows");
    hyper_norm_kernel = pipeline(@"hyper_norm");
    hyper_gates_kernel = pipeline(@"hyper_gates");
    hyper_mix_kernel = pipeline(@"hyper_mix");
    hyper_inject_kernel = pipeline(@"hyper_inject");
    route_logits_kernel = pipeline(@"route_logits"), route_top_k_kernel = pipeline(@"route_top_k");
    ple_gate_kernel = pipeline(@"ple_gate");
    tile_streams_kernel = pipeline(@"tile_streams");
    indexer_inputs_kernel = pipeline(@"indexer_inputs");
    indexer_blocks_kernel = pipeline(@"indexer_blocks");
    indexer_select_kernel = pipeline(@"indexer_select");
    sparse_attention_kernel = pipeline(@"sparse_attention");
    ple_conv_kernel = pipeline(@"ple_conv_4_3");
    expert_qmv_kernel = pipeline(@"expert_qmv");
    gather_qmm_kernel = pipeline(@"gather_qmm_rhs", {{201, true}, {202, true}});  // align_N, align_K (checked at load)
    sort_pairs_kernel = pipeline(@"sort_pairs");
    gather_pair_rows_kernel = pipeline(@"gather_pair_rows");
    combine_experts_kernel = pipeline(@"combine_experts");

    // full attention: kernel names fix head_dim 256 (bf16)
    if (!spec.full_layers().empty() && spec.head_dim != 256)
        throw std::runtime_error("GpuOps: attention kernels instantiated for head_dim 256 only");
    rotate_positions_kernel = pipeline(@"rope_bfloat16", {{1, true}, {2, false}, {3, false}});  // forward, traditional, hs_transpose
    write_keys_values_kernel = pipeline(@"write_kv_bfloat16_256");
    attention_short_context = pipeline(@"sdpa_vector_paged_bfloat16_256");
    attention_long_context_blocks[0] = pipeline(@"sdpa_vector_2pass_1_paged_bfloat16_256");
    attention_long_context_blocks[1] = pipeline(@"sdpa_vector_2pass_1_paged_bfloat16_256_tk1");
    attention_long_context_combine = pipeline(@"sdpa_vector_2pass_2_bfloat16_256");
    sigmoid_gate_kernel = pipeline(@"sigmoid_gate");
    // linear attention: kernel names fix the conv kernel and head shapes
    if (!spec.linear_layers().empty() &&
        (spec.conv_kernel != 4 || spec.linear_key_heads != 16 ||
         (spec.linear_value_heads != 16 && spec.linear_value_heads != 32 && spec.linear_value_heads != 48) || spec.linear_key_dim != 128 ||
         spec.linear_value_dim != 128))
        throw std::runtime_error("GpuOps: linear attention kernels instantiated for Qwen3.5-0.8B / 4B / 9B's and 27B's shapes only");
    conv_kernel = pipeline(@"conv1d_silu_4");
    conv_and_normalize_kernel = pipeline(@"conv_norm_qk_4");
    scale_query_key_kernel = pipeline(@"scale_qk");
    decay_and_update_rate_kernel = pipeline(@"gdn_gates_float");
    decay_and_update_rate_bf16_kernel = pipeline(@"gdn_gates_bfloat16");
    gated_delta_kernel =
        pipeline([NSString stringWithFormat:@"gated_delta_paged_bfloat16_128_128_16_%d", spec.linear_value_heads]);
    sample_kernel = pipeline(@"sample_bf16");
    feed_tokens_kernel = pipeline(@"feed_tokens");
    gather_keys_values_kernel = pipeline(@"gather_kv_bfloat16_256");
    causal_mask_kernel = pipeline(@"causal_mask");
    scale_kernel = pipeline(@"scale_bf16");
    softmax_kernel[0] = pipeline(@"block_softmax_precise_bfloat16");
    softmax_kernel[1] = pipeline(@"looped_softmax_precise_bfloat16");
    for (int rows = 0; rows < 3; rows++)
        for (int wide = 0; wide < 2; wide++)  // has_batch, do_axpby
            multiply_few_rows_bf16[rows][wide] = pipeline(
                [NSString stringWithFormat:@"gemv_wide_bfloat16_nv%d_kl%d", 3 + rows, 16 << wide], {{0, true}, {1, false}});
}

// The weights of the layer at prefix ("language_model.model.layers.<i>."), each field from its model-file key
// (docs/glossary.md maps one to the other); the caller sets full_index
GpuOps::Layer GpuOps::load_layer(const Weights& weights, const std::string& prefix, bool is_linear) {
    auto tensor_at = [&](const std::string& name) { return tensor(weights, prefix + name); };
    auto weights_at = [&](const std::string& name) { return quantized_weights(weights, prefix + name); };
    auto has = [&](const std::string& name) { return weights.st.tensors.count(prefix + name) > 0; };
    Layer layer{};
    layer.is_linear = is_linear;
    if (has("input_layernorm.weight")) {  // a plain residual (Qwen3.5), else hyper-connections (Qwen4)
        layer.attention_norm = tensor_at("input_layernorm.weight");
        layer.feed_forward_norm = tensor_at("post_attention_layernorm.weight");
    } else {
        layer.attention_hyper = hyper_connection(weights, prefix + "attn_hyper_connection.");
        layer.mlp_hyper = hyper_connection(weights, prefix + "mlp_hyper_connection.");
    }
    if (has("ple.conv1d.weight")) {  // Qwen4's n-gram layer (its tables stay on the CPU: ngram.h)
        layer.ple = {weights_at("ple.key_proj"), weights_at("ple.value_proj"), tensor_at("ple.norm_key.weight"),
                     tensor_at("ple.norm_query.weight"), tensor_at("ple.norm_conv.weight"), tensor_at("ple.conv1d.weight")};
        if (spec.ple_conv_kernel != 4 || spec.ngram_size != 3 || layer.ple.value.out_size != spec.hidden ||
            layer.ple.key.out_size != spec.hyper_streams * spec.hidden)
            throw std::runtime_error(prefix + "ple: kernels instantiated for conv kernel 4, dilation (ngram_size) 3");
    }
    if (has("mlp.gate_proj.weight")) {  // a dense feed-forward
        layer.feed_forward_gate = weights_at("mlp.gate_proj");
        layer.feed_forward_up = weights_at("mlp.up_proj");
        layer.feed_forward_down = weights_at("mlp.down_proj");
    }
    if (has("mlp.gate.weight")) {  // mixture of experts: the router stays bf16 (unquantized)
        const auto router = weights[prefix + "mlp.gate.weight"];
        if (router.t.dtype != "BF16" || router.t.shape != std::vector<int64_t>{spec.experts, spec.hidden} ||
            spec.experts > 256 || spec.experts_per_token > 16 || spec.hidden > 4096)
            throw std::runtime_error(prefix + "mlp.gate: route kernel takes bf16 [<= 256, <= 4096], top <= 16");
        layer.router = tensor_at("mlp.gate.weight");
        auto stacked = [&](const std::string& name) {  // [experts, out, in]: one expert's shape, experts back to back
            const auto packed = weights[prefix + name + ".weight"];
            QuantizedWeights one{tensor_at(name + ".weight"), tensor_at(name + ".scales"), tensor_at(name + ".biases"),
                                 (int)packed.t.shape[1], (int)packed.t.shape[2] * 8};
            if (packed.t.dtype != "U32" || packed.t.shape[0] != spec.experts || one.in_size % 512 || one.out_size % 32)
                throw std::runtime_error(prefix + name + ": expert kernels take 4-bit [experts, N % 32, K % 512]");
            return one;
        };
        layer.experts_gate = stacked("mlp.switch_mlp.gate_proj");
        layer.experts_up = stacked("mlp.switch_mlp.up_proj");
        layer.experts_down = stacked("mlp.switch_mlp.down_proj");
        layer.shared_gate = weights_at("mlp.shared_expert.gate_proj");
        layer.shared_up = weights_at("mlp.shared_expert.up_proj");
        layer.shared_down = weights_at("mlp.shared_expert.down_proj");
        layer.shared_expert_gate = weights_at("mlp.shared_expert_gate");
    }
    if (!layer.is_linear) {
        layer.attention_output = weights_at("self_attn.o_proj");
        layer.query_projection = weights_at("self_attn.q_proj");
        layer.key_projection = weights_at("self_attn.k_proj");
        layer.value_projection = weights_at("self_attn.v_proj");
        layer.query_norm = tensor_at("self_attn.q_norm.weight");
        layer.key_norm = tensor_at("self_attn.k_norm.weight");
        if (has("self_attn.indexer.index_qk_proj.weight")) {  // Qwen4's QSA indexer
            layer.indexer_projection = weights_at("self_attn.indexer.index_qk_proj");
            layer.indexer_query_norm = tensor_at("self_attn.indexer.q_layernorm.weight");
            layer.indexer_key_norm = tensor_at("self_attn.indexer.k_layernorm.weight");
            if (spec.indexer_head_dim != 128 || spec.indexer_compress_ratio != 4 || spec.indexer_heads > 16 ||
                spec.head_dim != 256 || layer.indexer_projection.out_size != (spec.indexer_heads + 1) * 128)
                throw std::runtime_error(prefix + "indexer: kernels built for 128-wide keys, blocks of 4, head_dim 256");
        }
        return layer;
    }
    layer.attention_output = weights_at("linear_attn.out_proj");
    layer.query_key_value_projection = weights_at("linear_attn.in_proj_qkv");
    layer.output_gate_projection = weights_at("linear_attn.in_proj_z");
    layer.update_rate_projection = weights_at("linear_attn.in_proj_b");
    layer.decay_projection = weights_at("linear_attn.in_proj_a");
    layer.conv_weights = tensor_at("linear_attn.conv1d.weight");
    layer.decay_log_base = tensor_at("linear_attn.A_log");
    layer.decay_bias = tensor_at("linear_attn.dt_bias");
    layer.output_norm = tensor_at("linear_attn.norm.weight");
    const std::string decay_log_base_type = weights[prefix + "linear_attn.A_log"].t.dtype;
    if ((decay_log_base_type != "F32" && decay_log_base_type != "BF16") ||
        weights[prefix + "linear_attn.conv1d.weight"].t.dtype != "BF16")
        throw std::runtime_error(prefix + "linear_attn: A_log F32 / BF16 and conv1d BF16 expected");
    if (decay_log_base_type == "BF16") decay_and_update_rate_kernel = decay_and_update_rate_bf16_kernel;
    return layer;
}

GpuOps::HyperConnection GpuOps::hyper_connection(const Weights& weights, const std::string& prefix) {
    HyperConnection hyper{tensor(weights, prefix + "hc_norm.weight"), quantized_weights(weights, prefix + "input_mix_weight_down"),
                          quantized_weights(weights, prefix + "input_mix_weight_up")};
    if (hyper.up.in_size != spec.hyper_lowrank || hyper.up.out_size != spec.hyper_streams * spec.hidden ||
        (hyper.down.out_size != spec.hyper_lowrank && hyper.down.out_size != spec.hyper_lowrank + spec.hyper_streams))
        throw std::runtime_error(prefix + ": shapes don't match hc_count / hc_lowrank");
    return hyper;
}

Workspace GpuOps::workspace(int chunk, int max_batch, int max_ctx) {
    Workspace ws = mem.workspace(chunk, max_batch);
    ws.max_rows = std::max(chunk, max_batch), ws.max_context = max_ctx;
    size_t row_bytes = (size_t)ws.max_rows * ELEM;
    ws.after_attention = mem.buffer(row_bytes * spec.hidden);
    ws.normalized = mem.buffer(row_bytes * spec.hidden);
    ws.projected = mem.buffer(row_bytes * spec.hidden);
    // merge_projections: the one-row merged outputs land in ws.gate_values, ws.query_and_gate and ws.query_key_value
    // (max_rows may be 1); apply_mtp's fc input [rows, 2 * hidden] too
    ws.gate_values = mem.buffer(std::max({row_bytes * layers[0].feed_forward_gate.out_size, layers[0].merged_gate_up.out_size * ELEM,
                                          spec.mtp ? row_bytes * 2 * spec.hidden : 0, (size_t)ELEM}));
    ws.up_values = mem.buffer(std::max<size_t>(row_bytes * layers[0].feed_forward_gate.out_size, ELEM));
    if (spec.hyper_streams > 1) {
        const size_t streams_bytes = row_bytes * spec.hyper_streams * spec.hidden;
        ws.hyper_normed = mem.buffer(streams_bytes);
        ws.hyper_up = mem.buffer(streams_bytes);
        ws.hyper_down = mem.buffer(row_bytes * (spec.hyper_lowrank + spec.hyper_streams));
        ws.hyper_low = mem.buffer(row_bytes * spec.hyper_lowrank);
        ws.attention_inject = mem.buffer((size_t)ws.max_rows * spec.hyper_streams * sizeof(float));
        ws.mlp_inject = mem.buffer((size_t)ws.max_rows * spec.hyper_streams * sizeof(float));
    }
    if (spec.indexer_heads) {
        const int blocks = max_ctx / spec.indexer_compress_ratio, budget = spec.indexer_budget / spec.indexer_compress_ratio;
        ws.indexer_qk = mem.buffer(row_bytes * (spec.indexer_heads + 1) * spec.indexer_head_dim);
        ws.indexer_queries = mem.buffer(row_bytes * spec.indexer_heads * spec.indexer_head_dim);
        ws.indexer_scores = mem.buffer((size_t)ws.max_rows * std::max(blocks, 1) * sizeof(float));
        ws.indexer_selected = mem.buffer((size_t)ws.max_rows * budget * sizeof(int32_t));
        ws.indexer_counts = mem.buffer((size_t)ws.max_rows * sizeof(int32_t));
    }
    if (!spec.ple_layers.empty()) {
        const size_t streams_bytes = row_bytes * spec.hyper_streams * spec.hidden;
        ws.ngram_embedding = mem.buffer(row_bytes * spec.ple_embed_dim);
        ws.ple_key = mem.buffer(streams_bytes), ws.ple_query = mem.buffer(streams_bytes);
        ws.ple_gated = mem.buffer(streams_bytes), ws.ple_normed = mem.buffer(streams_bytes);
        ws.ple_out = mem.buffer(streams_bytes), ws.ple_value = mem.buffer(row_bytes * spec.hidden);
    }
    if (spec.experts) {
        ws.router_logits = mem.buffer((size_t)ws.max_rows * spec.experts * sizeof(float));
        ws.expert_ids = mem.buffer((size_t)ws.max_rows * spec.experts_per_token * sizeof(int32_t));
        ws.expert_weights = mem.buffer((size_t)ws.max_rows * spec.experts_per_token * sizeof(float));
        const size_t pairs = (size_t)ws.max_rows * spec.experts_per_token;
        const int width = layers[0].experts_gate.out_size, shared_width = layers[0].shared_gate.out_size;
        ws.expert_rows = mem.buffer(pairs * spec.hidden * ELEM);
        ws.expert_gate = mem.buffer(pairs * width * ELEM);
        ws.expert_up = mem.buffer(pairs * width * ELEM);
        ws.expert_out = mem.buffer(pairs * spec.hidden * ELEM);
        ws.expert_offsets = mem.buffer(spec.experts * sizeof(int32_t));
        ws.expert_order = mem.buffer(pairs * sizeof(int32_t));
        ws.expert_position = mem.buffer(pairs * sizeof(int32_t));
        ws.shared_out = mem.buffer(row_bytes * spec.hidden);
        ws.shared_scale = mem.buffer(std::max<size_t>(row_bytes, 16));
        if (ws.gate_values.length < row_bytes * shared_width) ws.gate_values = mem.buffer(row_bytes * shared_width);
        if (ws.up_values.length < row_bytes * shared_width) ws.up_values = mem.buffer(row_bytes * shared_width);
    }
    size_t merged_query_key_value_size = 0, merged_linear_size = 0;
    for (const Layer& layer : layers) {
        merged_query_key_value_size = std::max<size_t>(merged_query_key_value_size, layer.merged_query_key_value.out_size);
        merged_linear_size = std::max<size_t>(merged_linear_size, layer.merged_linear_projections.out_size);
    }
    ws.query_and_gate = mem.buffer(std::max(row_bytes * 2 * spec.query_heads * spec.head_dim, merged_query_key_value_size * ELEM));
    if (ws.query_key_value.length < merged_linear_size * ELEM) ws.query_key_value = mem.buffer(merged_linear_size * ELEM);
    // split count * rows * out_size <= 512 tiles of 32 x 32 (see multiply_weights)
    ws.partial_sums = mem.buffer(512 * 32 * 32 * sizeof(float));
    const size_t heads = spec.query_heads, head_dim = spec.head_dim, heads_per_key_value = heads / spec.key_value_heads;
    ws.attention_heads = mem.buffer(row_bytes * heads * head_dim);
    // two-pass partials at max_ctx keys (blocks grow with keys): decode (max_batch rows of 1 query) or one prefill row
    // of 1 .. fused_queries queries (the fused path's longest; on a 'd' GPU fewer queries can take more blocks)
    const int fused_queries = std::min({chunk, 8, 32 / (int)heads_per_key_value});
    size_t partial_rows = max_batch * heads * two_pass_blocks(gpu, max_ctx, heads_per_key_value);
    for (int queries = 1; queries <= fused_queries; queries++)
        partial_rows = std::max(partial_rows, queries * heads * two_pass_blocks(gpu, max_ctx, heads_per_key_value * queries));
    ws.two_pass_partials = mem.buffer(partial_rows * head_dim * ELEM);
    ws.two_pass_sums = mem.buffer(partial_rows * sizeof(float));
    ws.two_pass_maxes = mem.buffer(partial_rows * sizeof(float));
    // the unfused fallback only: decode workspaces (chunk on the fused path) never gather
    const size_t gathered_rows = fused_attention_fits(chunk, (int)heads_per_key_value) ? 1 : ws.max_context;
    ws.gathered_keys = mem.buffer(spec.key_value_heads * gathered_rows * head_dim * ELEM);
    ws.gathered_values = mem.buffer(spec.key_value_heads * gathered_rows * head_dim * ELEM);
    ws.attention_scores = mem.buffer((size_t)std::max(chunk, 1) * ELEM * heads_per_key_value * gathered_rows);
    ws.normalized_query_key = mem.buffer(row_bytes * spec.conv_dim());
    ws.decay = mem.buffer((size_t)ws.max_rows * spec.linear_value_heads * sizeof(float));
    ws.update_rate = mem.buffer(row_bytes * spec.linear_value_heads);
    ws.next_token_ids = mem.buffer((size_t)ws.max_rows * sizeof(int32_t));
    return ws;
}

void GpuOps::look_up_embeddings(Buf token_ids, Buf output, int rows) {
    const QuantizedWeights& table = embed_tokens;
    [encoder setComputePipelineState:embed_kernel];
    set_buffer(encoder, table.packed, 0), set_buffer(encoder, table.scales, 1), set_buffer(encoder, table.biases, 2);
    set_buffer(encoder, token_ids, 3), set_buffer(encoder, output, 4);
    set_value(encoder, table.in_size, 5);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(table.in_size / 8, rows, 1)
                           threadsPerThreadgroup:MTLSizeMake(std::min(table.in_size / 8, 256), 1, 1)];
}

// mlx RMSNorm::eval_gpu: rms_single_row up to RMS_LOOPED_LIMIT (4096) wide, rms_looped above (27B hidden 5120)
void GpuOps::normalize(Buf weight, Buf input, Buf output, int rows, int width, float eps, uint32_t weight_stride) {
    const bool looped = width > 4096;
    id<MTLComputePipelineState> kernel = looped ? normalize_wide_kernel : normalize_kernel;
    uint32_t threads_per_group = looped ? (uint32_t)kernel.maxTotalThreadsPerThreadgroup : 32 * (((width + 3) / 4 + 31) / 32),
             axis_size = width;
    assert(threads_per_group <= kernel.maxTotalThreadsPerThreadgroup);
    [encoder setComputePipelineState:kernel];
    set_buffer(encoder, input, 0), set_buffer(encoder, weight, 1), set_buffer(encoder, output, 2);
    set_value(encoder, eps, 3), set_value(encoder, axis_size, 4), set_value(encoder, weight_stride, 5);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake((size_t)rows * threads_per_group, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(threads_per_group, 1, 1)];
}

// Qwen3NextRMSNormGated: precise_swiglu(input, gate, normalize(input, weight))
void GpuOps::normalize_and_gate(Buf weight, Buf input, Buf gate, Buf output, int rows, int width) {
    normalize(weight, input, output, rows, width);
    elementwise(activate_gate_precise_kernel, gate, output, output, (size_t)rows * width);
}

void GpuOps::elementwise(id<MTLComputePipelineState> kernel, Buf first, Buf second, Buf output, size_t count) {
    [encoder setComputePipelineState:kernel];
    set_buffer(encoder, first, 0), set_buffer(encoder, second, 1), set_buffer(encoder, output, 2);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(count, 256), 1, 1)];
}

void GpuOps::add(Buf first, Buf second, Buf output, size_t count) { elementwise(add_kernel, first, second, output, count); }
void GpuOps::activate_gate(Buf gate, Buf input, Buf output, size_t count) {
    elementwise(activate_gate_kernel, gate, input, output, count);
}

void GpuOps::bind_weights(id<MTLComputePipelineState> kernel, const QuantizedWeights& weights, Buf input) {
    [encoder setComputePipelineState:kernel];
    set_buffer(encoder, weights.packed, 0), set_buffer(encoder, weights.scales, 1), set_buffer(encoder, weights.biases, 2);
    set_buffer(encoder, input, 3);
}

// mlx QuantizedMatmul::eval_gpu with transpose, one batch, input row-contiguous [rows, in_size]: the same kernel, tile
// and grid choice (quantized.cpp v0.32.4: get_qmv_batch_limit, dispatch_qmv, qmv_wide, qmv, qmm_splitk, qmm).
void GpuOps::multiply_weights(const QuantizedWeights& weights, Buf input, Buf output, int rows) {
    const int out_size = weights.out_size, in_size = weights.in_size;
    // Batched decode, 7 <= rows <= 16: ours. Below 7 rows, small out_size (key / value_projection,
    // decay / update_rate_projection) and above 16 rows, MLX's kernels are as fast or faster (g12).
    if (is_decode && rows >= 7 && rows <= 16 && out_size >= 1024 && out_size % 32 == 0)
        return multiply_decode_batch(weights, input, output, rows);
    if (rows >= qmv_batch_limit(gpu, in_size, out_size)) return multiply_many_rows(weights, input, output, rows);
    // qmv_fast's shapes; others (Qwen4's hyper-connections: out 260, in 256) take qmv_wide even for one row, which
    // MLX doesn't (it runs qmv): checked by tolerance
    const bool fast_shape = in_size % 512 == 0 && out_size % 8 == 0;
    if (!fast_shape && !wide_vector_kernels(gpu))
        throw std::runtime_error("multiply_weights: K % 512 or N % 8 not 0 needs qmv_wide (M3 / M4 and later)");
    if ((rows >= 2 || !fast_shape) && wide_vector_kernels(gpu)) {  // qmv_wide: rows_per_group rows of input per threadgroup, 8 output rows per threadgroup
        const int passes = (rows + 4) / 5, rows_per_group = std::max(2, (rows + passes - 1) / passes);
        assert(rows_per_group >= 2 && rows_per_group <= 5);
        bind_weights(multiply_few_rows[rows_per_group], weights, input);
        set_buffer(encoder, output, 4), set_value(encoder, in_size, 5), set_value(encoder, out_size, 6);
        set_value(encoder, rows, 7);
        before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake((rows + rows_per_group - 1) / rows_per_group, (out_size + 7) / 8, 1)
                               threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        return;
    }
    // qmv_fast (grid x = rows), no partial rows (shapes checked at load)
    bind_weights(multiply_one_row, weights, input);
    set_buffer(encoder, output, 4), set_value(encoder, in_size, 5), set_value(encoder, out_size, 6);
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(rows, out_size / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
}

// qmm_t_decode (quantized.metal), not MLX's kernel, so not bit-exact with mlx-lm (checked by tolerance: test_batch).
// One row tile of 8 / 16 rows; split along in_size as MLX's heuristic, capped at 8 splits.
void GpuOps::multiply_decode_batch(const QuantizedWeights& weights, Buf input, Buf output, int rows) {
    const int out_size = weights.out_size, in_size = weights.in_size;
    const int column_tiles = out_size / 32, sixteen_rows = rows > 8;
    int split_count = std::min({std::max(1, 512 / column_tiles), 8, in_size / 64});
    while (split_count > 1 && in_size % (split_count * 64)) split_count--;
    const int split_size = in_size / split_count, split_stride = rows * out_size;
    const bool split = split_count > 1;
    bind_weights(multiply_decode_rows[sixteen_rows][split], weights, input);
    set_buffer(encoder, split ? Buf{partial_sums} : output, 4), set_value(encoder, in_size, 5);
    set_value(encoder, out_size, 6), set_value(encoder, rows, 7);
    set_value(encoder, split_size, 8), set_value(encoder, split_stride, 9);
    if (split) {
        assert((size_t)split_count * split_stride * sizeof(float) <= partial_sums.length);
        // ws.partial_sums, as in multiply_many_rows: an independent neighbour's sum of splits may still be reading it
        // (write-after-read, the g9 race). Guarded by review only: no test fails without it, because the partials are
        // written only after the ~20 us loop over in_size, by which time the sum has finished.
        independent = false;
    }
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(column_tiles, 1, split_count)
                           threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    if (split) sum_split_parts(output, rows, out_size, split_count, split_stride);
}

// MLX's qmm_t, or qmm_splitk while there are few tiles to spread over the GPU
void GpuOps::multiply_many_rows(const QuantizedWeights& weights, Buf input, Buf output, int rows) {
    const int out_size = weights.out_size, in_size = weights.in_size;
    const int column_tiles = (out_size + 31) / 32, row_tiles = (rows + 31) / 32;
    int split_count = std::min(std::max(1, 512 / (column_tiles * row_tiles)), in_size / 64);
    while (split_count > 1 && in_size % (split_count * 64)) split_count--;
    const bool aligned = out_size % 32 == 0;
    if (split_count <= 1) {  // MLX's qmm_t; 64 x 64 tiles from large_tiles_from_rows rows (quantized.metal: same values)
        const int tile = rows >= large_tiles_from_rows ? 64 : 32;
        bind_weights(tile == 64 ? multiply_tiles_64[out_size % 64 == 0] : multiply_tiles_32[aligned], weights, input);
        set_buffer(encoder, output, 4), set_value(encoder, in_size, 5), set_value(encoder, out_size, 6);
        set_value(encoder, rows, 7);
        before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake((out_size + tile - 1) / tile, (rows + tile - 1) / tile, 1)
                               threadsPerThreadgroup:MTLSizeMake(32, 2, 2)];
        return;
    }
    const int split_size = in_size / split_count, split_stride = rows * out_size;
    assert((size_t)split_count * split_stride * sizeof(float) <= partial_sums.length);
    bind_weights(multiply_split_inner[aligned], weights, input);
    set_buffer(encoder, {partial_sums}, 4), set_value(encoder, in_size, 5), set_value(encoder, out_size, 6);
    set_value(encoder, rows, 7), set_value(encoder, split_size, 8), set_value(encoder, split_stride, 9);
    independent = false;  // every multiply shares ws.partial_sums: an earlier sum of splits may still be reading it
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(column_tiles, row_tiles, split_count)
                           threadsPerThreadgroup:MTLSizeMake(32, 2, 2)];
    sum_split_parts(output, rows, out_size, split_count, split_stride);
}

// ws.partial_sums -> output (steel_gemm_splitk_accum), rows of out_size
void GpuOps::sum_split_parts(Buf output, int rows, int out_size, int split_count, int split_stride) {
    // get_block_dims(out_size, rows, 1): threadgroup sides 2^columns_log2 x 2^rows_log2, at most 1024 threads
    int columns_log2 = 0, rows_log2 = 0, total_log2 = 0;
    for (;;) {
        int before = total_log2;
        if (out_size >= 2 << columns_log2) columns_log2++, total_log2++;
        if (total_log2 == 10) break;
        if (rows >= 2 << rows_log2) rows_log2++, total_log2++;
        if (total_log2 == 10 || total_log2 == before) break;
    }
    [encoder setComputePipelineState:sum_splits];
    set_buffer(encoder, {partial_sums}, 0), set_buffer(encoder, output, 1), set_value(encoder, split_count, 2);
    set_value(encoder, split_stride, 3), set_value(encoder, out_size, 4);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(out_size, rows, 1)
                           threadsPerThreadgroup:MTLSizeMake(1 << columns_log2, 1 << rows_log2, 1)];
}

int GpuOps::rows_of(const Workspace& ws) {
    begin(ws);
    const int rows = ws.request_count * ws.tokens_per_request;
    assert(rows > 0 && rows <= ws.max_rows);
    return rows;
}

void GpuOps::embed(Workspace& ws) { look_up_embeddings({ws.token_ids}, {ws.residual}, rows_of(ws)); }

void GpuOps::embed_streams(Workspace& ws) {
    const int rows = rows_of(ws);
    look_up_embeddings({ws.token_ids}, {ws.normalized}, rows);
    [encoder setComputePipelineState:tile_streams_kernel];
    set_buffer(encoder, {ws.normalized}, 0), set_buffer(encoder, {ws.residual}, 1);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(spec.hidden, spec.hyper_streams, rows)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuOps::full_attention_inputs(int i, Workspace& ws) {
    assert(!layers.at(i).is_linear);
    start_layer(layers[i], ws, rows_of(ws));
}

void GpuOps::linear_attention_inputs(int i, Workspace& ws) {
    assert(layers.at(i).is_linear);
    start_layer(layers[i], ws, rows_of(ws));
}

void GpuOps::output_projection(int i, Workspace& ws) {
    const int rows = rows_of(ws);
    multiply_weights(layers.at(i).attention_output, {ws.attention_result}, {ws.projected}, rows);
}

void GpuOps::attention_output(int i, Workspace& ws) { add_attention_output(layers.at(i), ws, rows_of(ws)); }

void GpuOps::dense_mlp(int i, Workspace& ws) { add_feed_forward(layers.at(i), ws, rows_of(ws)); }

void GpuOps::final_norm(Workspace& ws) {
    const int rows = rows_of(ws);
    normalize(final_norm_weight, {ws.residual}, {ws.residual}, rows, spec.hidden);
}

// GatedResidual: ws.residual's streams -> normalized (the block's input, [rows, hidden]) and the block's inject
void GpuOps::mix_streams(const HyperConnection& hyper, Buf mixed, Buf inject, Workspace& ws, int rows) {
    const int streams = spec.hyper_streams, width = spec.hidden, lowrank = spec.hyper_lowrank;
    normalize_streams(hyper.norm, {ws.residual}, {ws.hyper_normed}, rows);
    multiply_weights(hyper.down, {ws.hyper_normed}, {ws.hyper_down}, rows);
    [encoder setComputePipelineState:hyper_gates_kernel];
    set_buffer(encoder, {ws.hyper_down}, 0), set_buffer(encoder, {ws.hyper_low}, 1), set_buffer(encoder, inject, 2);
    set_value(encoder, lowrank, 3), set_value(encoder, streams, 4);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(hyper.down.out_size, rows, 1)
                           threadsPerThreadgroup:MTLSizeMake(std::min(hyper.down.out_size, 256), 1, 1)];
    multiply_weights(hyper.up, {ws.hyper_low}, {ws.hyper_up}, rows);
    [encoder setComputePipelineState:hyper_mix_kernel];
    set_buffer(encoder, {ws.hyper_up}, 0), set_buffer(encoder, {ws.hyper_normed}, 1), set_buffer(encoder, mixed, 2);
    set_value(encoder, streams, 3);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(width, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// RMSNorm per hidden-wide stream (no weight) then * weight [streams * hidden]; output may be input
void GpuOps::normalize_streams(Buf weight, Buf input, Buf output, int rows) {
    [encoder setComputePipelineState:hyper_norm_kernel];
    set_buffer(encoder, input, 0), set_buffer(encoder, weight, 1), set_buffer(encoder, output, 2);
    set_value(encoder, spec.hidden, 3), set_value(encoder, 1e-6f, 4);
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(spec.hyper_streams, rows, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// PLELayer: ngram_embedding (the CPU's rows) and the residual streams -> residual += gated + silu(short conv)
void GpuOps::ple(int i, Workspace& ws) {
    const int rows = rows_of(ws), streams = spec.hyper_streams, width = spec.hidden;
    const Ple& ple = layers.at(i).ple;
    assert(ple.conv.buffer && "not an n-gram layer");
    multiply_weights(ple.key, {ws.ngram_embedding}, {ws.ple_key}, rows);
    normalize_streams(ple.norm_key, {ws.ple_key}, {ws.ple_key}, rows);
    multiply_weights(ple.value, {ws.ngram_embedding}, {ws.ple_value}, rows);
    normalize_streams(ple.norm_query, {ws.residual}, {ws.ple_query}, rows);
    [encoder setComputePipelineState:ple_gate_kernel];
    set_buffer(encoder, {ws.ple_key}, 0), set_buffer(encoder, {ws.ple_query}, 1), set_buffer(encoder, {ws.ple_value}, 2);
    set_buffer(encoder, {ws.ple_gated}, 3), set_value(encoder, width, 4);
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(streams, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    normalize_streams(ple.norm_conv, {ws.ple_gated}, {ws.ple_normed}, rows);
    [encoder setComputePipelineState:ple_conv_kernel];
    set_buffer(encoder, {ws.ple_normed}, 0), set_buffer(encoder, {ws.ple_gated}, 1), set_buffer(encoder, ple.conv, 2);
    set_buffer(encoder, {mem.arena_buffer}, 3), set_buffer(encoder, {ws.step_table}, 4);
    set_value(encoder, (uint64_t)mem.arena.unit_bytes, 5), set_value(encoder, (int)mem.state_units, 6);
    set_value(encoder, (uint64_t)mem.ple_state_offset(i), 7), set_value(encoder, ws.tokens_per_request, 8);
    set_buffer(encoder, {ws.ple_out}, 9), set_buffer(encoder, {ws.residual}, 10);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(streams * width, ws.request_count, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuOps::hyper_mix(int i, bool mlp, Workspace& ws) {
    const Layer& layer = layers.at(i);
    mix_streams(mlp ? layer.mlp_hyper : layer.attention_hyper, {ws.normalized},
                {mlp ? ws.mlp_inject : ws.attention_inject}, ws, rows_of(ws));
}

void GpuOps::hyper_inject(bool mlp, Workspace& ws) {
    const int rows = rows_of(ws);
    [encoder setComputePipelineState:hyper_inject_kernel];
    set_buffer(encoder, {ws.residual}, 0), set_buffer(encoder, {ws.projected}, 1);
    set_buffer(encoder, {mlp ? ws.mlp_inject : ws.attention_inject}, 2);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(spec.hidden, spec.hyper_streams, rows)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuOps::route(int i, Workspace& ws) {
    const int rows = rows_of(ws);
    assert(spec.experts % 8 == 0 && spec.experts <= 256 && spec.experts_per_token <= 16);
    [encoder setComputePipelineState:route_logits_kernel];
    set_buffer(encoder, {ws.normalized}, 0), set_buffer(encoder, layers.at(i).router, 1);
    set_buffer(encoder, {ws.router_logits}, 2), set_value(encoder, spec.hidden, 3), set_value(encoder, spec.experts, 4);
    set_value(encoder, rows, 5);
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(spec.experts / 8, (rows + 7) / 8, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder setComputePipelineState:route_top_k_kernel];
    set_buffer(encoder, {ws.router_logits}, 0), set_buffer(encoder, {ws.expert_ids}, 1);
    set_buffer(encoder, {ws.expert_weights}, 2), set_value(encoder, spec.experts, 3);
    set_value(encoder, spec.experts_per_token, 4);
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// SwitchGLU's gate / up / down for every (row, pick) pair: few rows by expert_qmv on the pairs in order, more sorted
// by expert through gather_qmm_rhs (mlx-lm sorts from 64 pairs, as here: 8 rows of top-8)
void GpuOps::multiply_experts(const QuantizedWeights& weights, Buf input, Buf output, Workspace& ws, int pairs,
                              bool sorted, int pairs_per_input) {
    if (!sorted) {
        [encoder setComputePipelineState:expert_qmv_kernel];
        set_buffer(encoder, weights.packed, 0), set_buffer(encoder, weights.scales, 1), set_buffer(encoder, weights.biases, 2);
        set_buffer(encoder, input, 3), set_buffer(encoder, {ws.expert_ids}, 4), set_buffer(encoder, output, 5);
        set_value(encoder, weights.in_size, 6), set_value(encoder, weights.out_size, 7), set_value(encoder, pairs_per_input, 8);
        before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(pairs, weights.out_size / 8, 1)
                               threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        return;
    }
    [encoder setComputePipelineState:gather_qmm_kernel];
    set_buffer(encoder, input, 0), set_buffer(encoder, weights.packed, 1), set_buffer(encoder, weights.scales, 2);
    set_buffer(encoder, weights.biases, 3), set_buffer(encoder, {ws.expert_offsets}, 4), set_buffer(encoder, output, 5);
    set_value(encoder, pairs, 6), set_value(encoder, weights.out_size, 7), set_value(encoder, weights.in_size, 8);
    set_value(encoder, spec.experts, 9);
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(weights.out_size / 32,
                                                                  std::min(pairs, (pairs + 15) / 16 + spec.experts - 1), 1)
                           threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
}

void GpuOps::experts(int i, Workspace& ws) {
    const int rows = rows_of(ws), top_k = spec.experts_per_token, pairs = rows * top_k, hidden = spec.hidden;
    const Layer& layer = layers.at(i);
    const int width = layer.experts_gate.out_size, shared_width = layer.shared_gate.out_size;
    const bool sorted = pairs >= 64;
    Buf input = {ws.normalized};
    if (sorted) {
        [encoder setComputePipelineState:sort_pairs_kernel];
        set_buffer(encoder, {ws.expert_ids}, 0), set_buffer(encoder, {ws.expert_offsets}, 1);
        set_buffer(encoder, {ws.expert_order}, 2), set_buffer(encoder, {ws.expert_position}, 3), set_value(encoder, pairs, 4);
        before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(spec.experts, 1, 1)];
        [encoder setComputePipelineState:gather_pair_rows_kernel];
        set_buffer(encoder, {ws.normalized}, 0), set_buffer(encoder, {ws.expert_order}, 1);
        set_buffer(encoder, {ws.expert_rows}, 2), set_value(encoder, top_k, 3);
        before_dispatch(), [encoder dispatchThreads:MTLSizeMake(hidden, pairs, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        input = {ws.expert_rows};
    }
    multiply_experts(layer.experts_gate, input, {ws.expert_gate}, ws, pairs, sorted, top_k);
    multiply_experts(layer.experts_up, input, {ws.expert_up}, ws, pairs, sorted, top_k);
    activate_gate({ws.expert_gate}, {ws.expert_up}, {ws.expert_gate}, (size_t)pairs * width);
    multiply_experts(layer.experts_down, {ws.expert_gate}, {ws.expert_out}, ws, pairs, sorted, 1);
    // the shared expert and its gate
    multiply_weights(layer.shared_gate, {ws.normalized}, {ws.gate_values}, rows);
    multiply_weights(layer.shared_up, {ws.normalized}, {ws.up_values}, rows);
    activate_gate({ws.gate_values}, {ws.up_values}, {ws.gate_values}, (size_t)rows * shared_width);
    multiply_weights(layer.shared_down, {ws.gate_values}, {ws.shared_out}, rows);
    multiply_weights(layer.shared_expert_gate, {ws.normalized}, {ws.shared_scale}, rows);
    [encoder setComputePipelineState:combine_experts_kernel];
    set_buffer(encoder, {ws.expert_out}, 0), set_buffer(encoder, {ws.expert_weights}, 1);
    set_buffer(encoder, {ws.expert_position}, 2), set_buffer(encoder, {ws.shared_out}, 3);
    set_buffer(encoder, {ws.shared_scale}, 4), set_buffer(encoder, {ws.projected}, 5);
    set_value(encoder, top_k, 6), set_value(encoder, (int)sorted, 7);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(hidden, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Into residual itself: the mix reads only hyper_normed / hyper_up once the streams are normed
void GpuOps::mix_final_streams(Workspace& ws) { mix_streams(mixer, {ws.residual}, {}, ws, rows_of(ws)); }

void GpuOps::full_attention(int i, Workspace& ws) {
    begin(ws);
    assert(!layers.at(i).is_linear);
    full_attention(layers[i], ws);
}

void GpuOps::sparse_attention(int i, Workspace& ws) {
    begin(ws);
    assert(layers.at(i).indexer_projection.out_size && "no indexer in this layer");
    full_attention(layers[i], ws, true);
}

void GpuOps::gated_delta(int i, Workspace& ws) {
    begin(ws);
    assert(layers.at(i).is_linear);
    linear_attention(i, layers[i], ws);
}

// tools/spec/accept.py MTP: norm(layer(fc(concatenate([pre_fc_norm_embedding(embed(token)), pre_fc_norm_hidden(hidden)]))))
void GpuOps::apply_mtp(Workspace& ws, Buf hidden, Buf token_ids) {
    begin(ws);
    const int rows = ws.request_count * ws.tokens_per_request, width = spec.hidden;
    assert(spec.mtp && (ws.request_count == 1 || ws.tokens_per_request == 1) && rows > 0 && rows <= ws.max_rows);
    look_up_embeddings(token_ids, {ws.projected}, rows);
    if (rows == 1) {  // one row is already [first | second]
        normalize(mtp_norm_embedding, {ws.projected}, {ws.gate_values}, 1, width);
        normalize(mtp_norm_hidden, hidden, {ws.gate_values, width * ELEM}, 1, width);
    } else {
        normalize(mtp_norm_embedding, {ws.projected}, {ws.normalized}, rows, width);
        independent = true, normalize(mtp_norm_hidden, hidden, {ws.after_attention}, rows, width);
        [encoder setComputePipelineState:concat_rows_kernel];
        set_buffer(encoder, {ws.normalized}, 0), set_buffer(encoder, {ws.after_attention}, 1);
        set_buffer(encoder, {ws.gate_values}, 2);
        before_dispatch(), [encoder dispatchThreads:MTLSizeMake(2 * width, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    multiply_weights(mtp_fc, {ws.gate_values}, {ws.residual}, rows);
    start_layer(mtp_layer, ws, rows);
    full_attention(mtp_layer, ws);
    add_attention_output(mtp_layer, ws, rows);
    add_feed_forward(mtp_layer, ws, rows);
    normalize(mtp_norm, {ws.residual}, {ws.residual}, rows, width);
}

void GpuOps::draft_tokens(Workspace& ws, Buf head_output, const std::vector<id<MTLBuffer>>& chain_tables) {
    begin(ws);
    const int k = 1 + (int)chain_tables.size(), vocab_size = lm.out_size;
    const size_t scores_bytes = (size_t)vocab_size * ELEM;
    assert(ws.next_token_scores.length >= k * scores_bytes && ws.next_token_ids.length >= k * sizeof(int32_t));
    const id<MTLBuffer> table = ws.step_table;
    const int requests = ws.request_count, tokens = ws.tokens_per_request;
    ws.request_count = 1, ws.tokens_per_request = 1;
    for (int j = 0; j < k; j++) {
        if (j) {  // the head on its own output and draft j - 1, one position on
            ws.step_table = chain_tables[j - 1];
            apply_mtp(ws, j == 1 ? head_output : Buf{ws.residual}, {ws.next_token_ids, (j - 1) * sizeof(int32_t)});
        }
        multiply_weights(lm, j ? Buf{ws.residual} : head_output, {ws.next_token_scores, j * scores_bytes}, 1);
        greedy_tokens({ws.next_token_scores, j * scores_bytes}, {ws.next_token_ids, j * sizeof(int32_t)}, 1, vocab_size);
    }
    ws.step_table = table, ws.request_count = requests, ws.tokens_per_request = tokens;
}

// after_attention = residual + attention_output(attention_result)
void GpuOps::add_attention_output(const Layer& previous, Workspace& ws, int rows) {
    multiply_weights(previous.attention_output, {ws.attention_result}, {ws.projected}, rows);
    add({ws.residual}, {ws.projected}, {ws.after_attention}, (size_t)rows * spec.hidden);
}

// residual = after_attention + feed-forward of feed_forward_norm(after_attention)
void GpuOps::add_feed_forward(const Layer& previous, Workspace& ws, int rows) {
    const int hidden = spec.hidden, gate_size = previous.feed_forward_gate.out_size;
    normalize(previous.feed_forward_norm, {ws.after_attention}, {ws.normalized}, rows, hidden);
    if (merge_projections && rows == 1) {
        multiply_weights(previous.merged_gate_up, {ws.normalized}, {ws.gate_values}, rows);
        activate_gate({ws.gate_values}, {ws.gate_values, gate_size * ELEM}, {ws.gate_values}, gate_size);
    } else {
        multiply_weights(previous.feed_forward_gate, {ws.normalized}, {ws.gate_values}, rows);
        independent = true, multiply_weights(previous.feed_forward_up, {ws.normalized}, {ws.up_values}, rows);
        activate_gate({ws.gate_values}, {ws.up_values}, {ws.gate_values}, (size_t)rows * gate_size);
    }
    multiply_weights(previous.feed_forward_down, {ws.gate_values}, {ws.projected}, rows);
    add({ws.after_attention}, {ws.projected}, {ws.residual}, (size_t)rows * hidden);
}

// normalized = attention_norm(residual), then the projections attention reads. With hyper-connections there is no
// attention_norm: hyper_mix already wrote normalized.
void GpuOps::start_layer(const Layer& layer, Workspace& ws, int rows) {
    if (layer.attention_norm.buffer) normalize(layer.attention_norm, {ws.residual}, {ws.normalized}, rows, spec.hidden);
    const bool merged = merge_projections && rows == 1;
    if (layer.is_linear && merged) {
        multiply_weights(layer.merged_linear_projections, {ws.normalized}, {ws.query_key_value}, rows);
        return;
    }
    if (layer.is_linear) {
        multiply_weights(layer.query_key_value_projection, {ws.normalized}, {ws.query_key_value}, rows);
        independent = true, multiply_weights(layer.output_gate_projection, {ws.normalized}, {ws.output_gate}, rows);
        independent = true, multiply_weights(layer.update_rate_projection, {ws.normalized}, {ws.update_rate_input}, rows);
        independent = true, multiply_weights(layer.decay_projection, {ws.normalized}, {ws.decay_input}, rows);
        return;
    }
    const int head_dim = spec.head_dim;
    multiply_weights(merged ? layer.merged_query_key_value : layer.query_projection, {ws.normalized}, {ws.query_and_gate}, rows);
    [encoder setComputePipelineState:split_query_gate_kernel];
    set_buffer(encoder, {ws.query_and_gate}, 0), set_buffer(encoder, {ws.query}, 1), set_buffer(encoder, {ws.query_gate}, 2);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(head_dim, (size_t)rows * spec.query_heads, 1)
                           threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
    normalize(layer.query_norm, {ws.query}, {ws.query}, rows * spec.query_heads, head_dim);
    if (layer.indexer_projection.out_size)
        independent = true, multiply_weights(layer.indexer_projection, {ws.normalized}, {ws.indexer_qk}, rows);
    if (merged) {  // key, value follow query | gate in ws.query_and_gate; value stays there (full_attention reads it)
        independent = true, normalize(layer.key_norm, {ws.query_and_gate, layer.query_projection.out_size * ELEM}, {ws.key},
                                      spec.key_value_heads, head_dim);
        return;
    }
    independent = true, multiply_weights(layer.key_projection, {ws.normalized}, {ws.key}, rows);
    normalize(layer.key_norm, {ws.key}, {ws.key}, rows * spec.key_value_heads, head_dim);
    independent = true, multiply_weights(layer.value_projection, {ws.normalized}, {ws.value}, rows);
}

// mlx Matmul::eval_gpu for the fallback's two multiplies (matmul.cpp): batch [key_value_heads, heads_per_key_value]
// never collapses (the repeat stride of keys / values is 0), that many batches rule out split-k, so: gemv_wide when
// the second is transposed, 2 <= rows <= 15 and gen >= 15, else steel_matmul_regular_axpby with gemm_tiles (MLX
// sizes them by all query heads' outputs). Run here one key_value head at a time (batch [1, heads_per_key_value]):
// every batch is computed alone, so the split is bit-exact.
void GpuOps::multiply_bf16(bool second_transposed, Buf first, Buf second, Buf output, int rows, int columns, int inner,
                           int first_row_stride, int second_row_stride, int output_row_stride,
                           const int64_t first_batch_strides[2], const int64_t second_batch_strides[2],
                           int64_t output_batch_stride) {
    const int batches = spec.query_heads / spec.key_value_heads, batch_shape[2] = {1, batches};
    int passes = (rows + 4) / 5;
    assert(rows >= 2 && columns >= 2);  // min(M, N) == 1 would be MLX's gemv: the fallback runs from 6 queries
    if (second_transposed && wide_vector_kernels(gpu) && passes <= 3 && inner % 4 == 0) {  // gemv_wide_config (aligned)
        assert(output_batch_stride == (int64_t)rows * columns);              // gemv_wide writes [batch, rows, columns] densely
        int rows_per_pass = (rows + passes - 1) / passes, inner_lanes = passes == 1 || columns <= 64 ? 32 : 16;
        assert(rows_per_pass >= 3 && rows_per_pass <= 5);  // rows 6..15: the fallback runs above 8 queries, or above 32 / heads_per_key_value
        [encoder setComputePipelineState:multiply_few_rows_bf16[rows_per_pass - 3][inner_lanes == 32]];
        set_buffer(encoder, second, 0), set_buffer(encoder, first, 1), set_buffer(encoder, output, 3);
        set_value(encoder, inner, 4), set_value(encoder, columns, 5), set_value(encoder, rows, 6);
        set_value(encoder, second_row_stride, 7), set_value(encoder, first_row_stride, 8);
        set_value(encoder, 2, 11);
        [encoder setBytes:batch_shape length:sizeof batch_shape atIndex:12];
        [encoder setBytes:first_batch_strides length:2 * sizeof(int64_t) atIndex:13];
        [encoder setBytes:second_batch_strides length:2 * sizeof(int64_t) atIndex:14];
        before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(columns >= 65536 ? 1 : passes, (columns + 3) / 4, batches)
                               threadsPerThreadgroup:MTLSizeMake(32, inner_lanes / 8, 1)];
        return;
    }
    const GemmTiles tiles = gemm_tiles(gpu, second_transposed, (int64_t)spec.query_heads * rows * columns, rows, columns, inner);
    const bool rows_aligned = rows % tiles.bm == 0, columns_aligned = columns % tiles.bn == 0, inner_aligned = inner % tiles.bk == 0;
    NSString* name = [NSString stringWithFormat:@"steel_gemm_fused_n%c_bfloat16_bfloat16_bm%d_bn%d_bk%d_wm%d_wn%d",
                                                second_transposed ? 't' : 'n', tiles.bm, tiles.bn, tiles.bk, tiles.wm, tiles.wn];
    __strong id<MTLComputePipelineState>& kernel =
        multiply_tiles_bf16[std::string(name.UTF8String) + char('0' + rows_aligned * 4 + columns_aligned * 2 + inner_aligned)];
    if (!kernel)  // has_batch, use_out_source, do_axpby, align_M, align_N, align_K
        kernel = pipeline(name, {{10, true}, {100, false}, {110, false}, {200, rows_aligned}, {201, columns_aligned},
                                 {202, inner_aligned}});
    [encoder setComputePipelineState:kernel];
    const int column_tiles = (columns + tiles.bn - 1) / tiles.bn, row_tiles = (rows + tiles.bm - 1) / tiles.bm;
    mlx::steel::GEMMParams params{rows, columns, inner, first_row_stride, second_row_stride, output_row_stride,
                                  column_tiles, row_tiles, first_batch_strides[1], second_batch_strides[1],
                                  output_batch_stride, 0, inner / tiles.bk, 2};
    const int64_t strides[4] = {first_batch_strides[0], first_batch_strides[1], second_batch_strides[0], second_batch_strides[1]};
    set_buffer(encoder, first, 0), set_buffer(encoder, second, 1), set_buffer(encoder, output, 3), set_value(encoder, params, 4);
    [encoder setBytes:batch_shape length:sizeof batch_shape atIndex:6];
    [encoder setBytes:strides length:sizeof strides atIndex:7];
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(column_tiles, row_tiles, batches)
                           threadsPerThreadgroup:MTLSizeMake(32, tiles.wn, tiles.wm)];
}

// gpu.py _linear, batched: one dispatch per op over all rows (MLX runs them one row at a time; every kernel here
// computes a row the same way regardless of the request count). Same lane contract as full_attention: one request is
// a prefill row with ws.tokens_per_request == n, more are decode (one token each, rows with n == 0 skipped).
void GpuOps::linear_attention(int i, const Layer& layer, Workspace& ws) {
    const int requests = ws.request_count, tokens = ws.tokens_per_request, rows = requests * tokens;
    const int conv_dim = spec.conv_dim(), value_heads = spec.linear_value_heads;
    const uint32_t* table_words = (const uint32_t*)ws.step_table.contents;
    // the table must carry every row's state span: the kernels index it with state_units = mem.state_units
    // checkpoint_states: the row lists the state set read, then one set per token (written after that token)
    const uint32_t state_sets = ws.checkpoint_states ? 1 + tokens : 1;
    assert((int)table_words[0] == requests && table_words[1] == mem.state_units * state_sets && rows <= ws.max_rows &&
           (requests == 1 || tokens == 1) && (!ws.checkpoint_states || (requests == 1 && tokens > 1)));
    for (int b = 0; b < requests; b++)
        assert(requests == 1 ? (int)table_words[2 + requests + b] == tokens : (int)table_words[2 + requests + b] <= tokens);
    const uint64_t conv_offset = mem.state_offset(i), delta_offset = conv_offset + mem.conv_bytes;
    // gated_delta_paged reads each lane's 32 floats as one run: runs must not cross a unit
    assert(mem.arena.unit_bytes % 128 == 0 && delta_offset % 128 == 0);
    // merge_projections: linear_attention_inputs wrote [query_key_value | output_gate | update_rate | decay] as one row in
    // ws.query_key_value
    const bool merged = merge_projections && rows == 1;
    const size_t value_size = (size_t)value_heads * spec.linear_value_dim;
    const Buf output_gate = merged ? Buf{ws.query_key_value, conv_dim * ELEM} : Buf{ws.output_gate};
    const Buf update_rate_input = merged ? Buf{ws.query_key_value, (conv_dim + value_size) * ELEM} : Buf{ws.update_rate_input};
    const Buf decay_input = merged ? Buf{ws.query_key_value, (conv_dim + value_size + value_heads) * ELEM} : Buf{ws.decay_input};

    conv_and_normalize(layer, ws, conv_offset);
    update_state(decay_input, update_rate_input, layer, ws, delta_offset);
    normalize_and_gate(layer.output_norm, {ws.attention_result}, output_gate, {ws.attention_result}, rows * value_heads,
                       spec.linear_value_dim);
}

// The conv over the last conv_kernel tokens (its state in the row's span), then query and key normalized and scaled
// into ws.normalized_query_key
void GpuOps::conv_and_normalize(const Layer& layer, Workspace& ws, uint64_t conv_offset) {
    const int requests = ws.request_count, tokens = ws.tokens_per_request, rows = requests * tokens;
    const int conv_dim = spec.conv_dim(), key_head_dim = spec.linear_key_dim, key_dim = spec.linear_key_heads * key_head_dim;
    const uint64_t unit_bytes = mem.arena.unit_bytes;
    const int state_units = (int)mem.state_units;
    id<MTLBuffer> arena = mem.arena_buffer, table = ws.step_table;
    const double inverse_scale = std::pow((double)key_head_dim, -0.5);
    if (tokens == 1) {  // decode: conv, norm and scales fused (conv_norm_qk), same eps and scales as below
        const float eps = (float)(1e-6 * inverse_scale * inverse_scale), query_scale = (float)(inverse_scale * inverse_scale);
        assert(conv_dim % key_head_dim == 0 && key_dim % key_head_dim == 0);
        [encoder setComputePipelineState:conv_and_normalize_kernel];
        set_buffer(encoder, {ws.query_key_value}, 0), set_buffer(encoder, layer.conv_weights, 1);
        set_buffer(encoder, {arena}, 2), set_buffer(encoder, {table}, 3);
        set_value(encoder, unit_bytes, 4), set_value(encoder, state_units, 5), set_value(encoder, conv_offset, 6);
        set_buffer(encoder, {ws.normalized_query_key}, 7);
        set_value(encoder, eps, 8), set_value(encoder, query_scale, 9), set_value(encoder, (float)inverse_scale, 10);
        set_value(encoder, key_dim, 11);
        before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(conv_dim / key_head_dim, requests, 1)
                               threadsPerThreadgroup:MTLSizeMake(key_head_dim, 1, 1)];
        return;
    }
    [encoder setComputePipelineState:conv_kernel];
    set_buffer(encoder, {ws.query_key_value}, 0), set_buffer(encoder, layer.conv_weights, 1);
    set_buffer(encoder, {arena}, 2), set_buffer(encoder, {table}, 3);
    set_value(encoder, unit_bytes, 4), set_value(encoder, state_units, 5), set_value(encoder, conv_offset, 6);
    set_value(encoder, tokens, 7), set_value(encoder, checkpoint_stride(ws), 8);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(conv_dim, requests, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // normalize_qk: rms_norm without weight (eps scaled to the mean), then the scales. Rows of 128 over the whole
    // conv output (value too, into scratch; only query / key are used), as MLX norms the query / key slices.
    normalize({one_bf16}, {ws.query_key_value}, {ws.normalized_query_key}, rows * (conv_dim / key_head_dim), key_head_dim,
              (float)(1e-6 * inverse_scale * inverse_scale), 0);
    [encoder setComputePipelineState:scale_query_key_kernel];
    set_buffer(encoder, {ws.normalized_query_key}, 0), set_value(encoder, (float)(inverse_scale * inverse_scale), 1);
    set_value(encoder, (float)inverse_scale, 2), set_value(encoder, conv_dim, 3);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(2 * key_dim, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// The decay and update rate per head (gdn_gates), then the gated delta rule over the state in place (gated_delta_paged)
// -> ws.attention_result
void GpuOps::update_state(Buf decay_input, Buf update_rate_input, const Layer& layer, Workspace& ws, uint64_t delta_offset) {
    const int requests = ws.request_count, tokens = ws.tokens_per_request, rows = requests * tokens;
    const int conv_dim = spec.conv_dim(), value_heads = spec.linear_value_heads;
    const int key_dim = spec.linear_key_heads * spec.linear_key_dim;
    const uint64_t unit_bytes = mem.arena.unit_bytes;
    const int state_units = (int)mem.state_units;
    id<MTLBuffer> arena = mem.arena_buffer, table = ws.step_table;

    independent = true;
    [encoder setComputePipelineState:decay_and_update_rate_kernel];
    set_buffer(encoder, decay_input, 0), set_buffer(encoder, update_rate_input, 1), set_buffer(encoder, layer.decay_log_base, 2);
    set_buffer(encoder, layer.decay_bias, 3), set_buffer(encoder, {ws.decay}, 4), set_buffer(encoder, {ws.update_rate}, 5);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(value_heads, rows, 1) threadsPerThreadgroup:MTLSizeMake(value_heads, 1, 1)];

    // mlx-lm: grid (32, linear_value_dim / 8, requests * value_heads), threadgroup (32, 2, 1)
    [encoder setComputePipelineState:gated_delta_kernel];
    set_buffer(encoder, {ws.normalized_query_key}, 0), set_buffer(encoder, {ws.normalized_query_key, (size_t)key_dim * ELEM}, 1);
    set_buffer(encoder, {ws.query_key_value, 2 * (size_t)key_dim * ELEM}, 2);
    set_buffer(encoder, {ws.decay}, 3), set_buffer(encoder, {ws.update_rate}, 4), set_buffer(encoder, {arena}, 5);
    set_buffer(encoder, {ws.attention_result}, 6), set_buffer(encoder, {table}, 7);
    set_value(encoder, tokens, 8), set_value(encoder, conv_dim, 9), set_value(encoder, unit_bytes, 10);
    set_value(encoder, state_units, 11), set_value(encoder, delta_offset, 12), set_value(encoder, checkpoint_stride(ws), 13);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(32, spec.linear_value_dim / 8, requests * value_heads)
                           threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
}

// the kernels' checkpoint: one state set's bytes in the row's span when ws.checkpoint_states, else 0
uint64_t GpuOps::checkpoint_stride(const Workspace& ws) const {
    return ws.checkpoint_states ? (uint64_t)mem.state_units * mem.arena.unit_bytes : 0;
}

static KeyValueLayout key_value_layout(const Memory& mem, const ModelSpec& spec, int full_layer) {
    return KeyValueLayout{mem.arena.unit_bytes / ELEM, mem.page_tokens, spec.key_value_heads, full_layer};
}

// mlx-lm: head_dim ** -0.5
static float attention_scale(int head_dim) { return 1.0f / std::sqrt((float)head_dim); }

// gpu.py _full, batched: one dispatch per op over all rows. MLX v0.32.4 ops in Python's order: fast::rope on query
// and key, write_kv, fast::scaled_dot_product_attention (sdpa_vector / 2-pass while fused_attention_fits),
// * sigmoid(query_gate). Lane contract: Python's GPU path never pads, and MLX picks kernels by query length, so
// ws.tokens_per_request is the row's n_valid when there is one request (prefill; g6's ANE lane converts its padded
// output to n rows before the arena step). More requests is decode: one token each, rows with n == 0 are skipped.
void GpuOps::full_attention(const Layer& layer, Workspace& ws, bool sparse) {
    const int requests = ws.request_count, tokens = ws.tokens_per_request, heads = spec.query_heads,
              head_dim = spec.head_dim;
    const uint32_t* table_words = (const uint32_t*)ws.step_table.contents;  // the CPU wrote it this step
    assert((int)table_words[0] == requests && requests * tokens <= ws.max_rows && (requests == 1 || tokens == 1));
    int shortest_context = INT_MAX, longest_context = 0;
    for (int b = 0; b < requests; b++) {
        int pos = table_words[2 + b], n = table_words[2 + requests + b], context = pos + n;
        assert((requests == 1 ? n == tokens : n <= tokens) && context <= ws.max_context &&
               table_words[3 + 2 * requests + b] - table_words[2 + 2 * requests + b] >= mem.units_for(context));
        if (n) shortest_context = std::min(shortest_context, context), longest_context = std::max(longest_context, context);
    }
    if (!longest_context) return;

    rotate_positions(ws.query, heads, ws);
    independent = true, rotate_positions(ws.key, spec.key_value_heads, ws);
    write_keys_values(layer, ws);
    if (sparse && index_blocks(layer, ws, longest_context)) {
        [encoder setComputePipelineState:sparse_attention_kernel];
        set_buffer(encoder, {ws.query}, 0), set_buffer(encoder, {mem.arena_buffer}, 1), set_buffer(encoder, {ws.step_table}, 2);
        set_value(encoder, key_value_layout(mem, spec, layer.full_index), 3);
        set_buffer(encoder, {ws.indexer_selected}, 4), set_buffer(encoder, {ws.indexer_counts}, 5);
        set_buffer(encoder, {ws.attention_heads}, 6), set_value(encoder, tokens, 7);
        set_value(encoder, spec.indexer_budget / spec.indexer_compress_ratio, 8), set_value(encoder, attention_scale(head_dim), 9);
        before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(spec.key_value_heads, requests * tokens, 1)
                               threadsPerThreadgroup:MTLSizeMake(32 * heads / spec.key_value_heads, 1, 1)];
    } else if (fused_attention_fits(tokens, heads / spec.key_value_heads))
        attention_fused(layer, ws, shortest_context, longest_context);
    else
        attention_unfused(layer, ws, longest_context);

    [encoder setComputePipelineState:sigmoid_gate_kernel];
    set_buffer(encoder, {ws.attention_heads}, 0), set_buffer(encoder, {ws.query_gate}, 1);
    set_buffer(encoder, {ws.attention_result}, 2), set_value(encoder, tokens, 3);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(head_dim, heads, requests * tokens)
                           threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
}

struct IndexerLayout {  // kernels/indexer.metal's
    uint64_t unit, raw, block;
    int page_tokens, tokens, n_state;
};

// QSAIndexer: queries and raw keys from ws.indexer_qk, the block keys this step completes; then, when some row has more
// complete blocks than the budget (indexer_budget / compress_ratio), each row's selection (true: sparse_attention
// reads it). Below that every row attends to its whole past, as the reference's causal mask.
bool GpuOps::index_blocks(const Layer& layer, Workspace& ws, int longest_context) {
    const int rows = ws.request_count * ws.tokens_per_request, heads = spec.indexer_heads;
    const int ratio = spec.indexer_compress_ratio, budget = spec.indexer_budget / ratio;
    const IndexerLayout layout{mem.arena.unit_bytes, mem.indexer_offset(layer.full_index, 0, 0),
                               mem.indexer_offset(layer.full_index, 1, 0), mem.page_tokens, ws.tokens_per_request,
                               (int)mem.state_units};
    const float log2_base = std::log2(ROTATION_BASE);
    [encoder setComputePipelineState:indexer_inputs_kernel];
    set_buffer(encoder, {ws.indexer_qk}, 0), set_buffer(encoder, layer.indexer_query_norm, 1);
    set_buffer(encoder, {ws.indexer_queries}, 2), set_buffer(encoder, {mem.arena_buffer}, 3);
    set_buffer(encoder, {ws.step_table}, 4), set_value(encoder, layout, 5), set_value(encoder, log2_base, 6);
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(heads + 1, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder setComputePipelineState:indexer_blocks_kernel];
    set_buffer(encoder, layer.indexer_key_norm, 0), set_buffer(encoder, {mem.arena_buffer}, 1);
    set_buffer(encoder, {ws.step_table}, 2), set_value(encoder, layout, 3), set_value(encoder, log2_base, 4);
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(ws.tokens_per_request / ratio + 1, ws.request_count, 1)
                           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (longest_context / ratio <= budget) return false;
    [encoder setComputePipelineState:indexer_select_kernel];
    set_buffer(encoder, {ws.indexer_queries}, 0), set_buffer(encoder, {mem.arena_buffer}, 1);
    set_buffer(encoder, {ws.step_table}, 2), set_value(encoder, layout, 3), set_buffer(encoder, {ws.indexer_scores}, 4);
    set_buffer(encoder, {ws.indexer_selected}, 5), set_buffer(encoder, {ws.indexer_counts}, 6), set_value(encoder, heads, 7);
    set_value(encoder, budget, 8), set_value(encoder, ws.max_context / ratio, 9);
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    return true;
}

// mlx fast::rope (rope.cpp), in place: the first ROTATED_DIMS of each head rotate, the rest stays (MLX copies it).
// Batched kernel "rope_bfloat16", per-row offsets = the table's pos words.
void GpuOps::rotate_positions(id<MTLBuffer> heads_buffer, int heads, const Workspace& ws) {
    const int head_dim = spec.head_dim;
    [encoder setComputePipelineState:rotate_positions_kernel];
    set_buffer(encoder, {heads_buffer}, 0), set_buffer(encoder, {heads_buffer}, 1);
    set_buffer(encoder, {ws.step_table, 8}, 2), set_value(encoder, 1.0f, 3);
    int64_t strides[3] = {head_dim, (int64_t)heads * head_dim, 1};
    [encoder setBytes:strides length:sizeof strides atIndex:4];
    [encoder setBytes:strides length:sizeof strides atIndex:5];
    set_value(encoder, (int64_t)1, 6), set_value(encoder, heads, 7), set_value(encoder, std::log2(ROTATION_BASE), 10);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(ROTATED_DIMS / 2, ws.tokens_per_request, ws.request_count * ((heads + 3) / 4))
                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void GpuOps::write_keys_values(const Layer& layer, Workspace& ws) {
    const int tokens = ws.tokens_per_request, head_dim = spec.head_dim;
    [encoder setComputePipelineState:write_keys_values_kernel];
    // merge_projections: value is still in full_attention_inputs' [query | gate | key | value] row in ws.query_and_gate
    const Buf value = merge_projections && ws.request_count * tokens == 1
                          ? Buf{ws.query_and_gate, (size_t)(layer.query_projection.out_size + layer.key_projection.out_size) * ELEM}
                          : Buf{ws.value};
    set_buffer(encoder, {ws.key}, 0), set_buffer(encoder, value, 1), set_buffer(encoder, {mem.arena_buffer}, 2);
    set_buffer(encoder, {ws.step_table}, 3);
    set_value(encoder, key_value_layout(mem, spec, layer.full_index), 4), set_value(encoder, tokens, 5);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(head_dim, spec.key_value_heads, ws.request_count * tokens)
                           threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
}

// MLX: sdpa_vector, the two-pass kernel from two_pass_from keys. Rows pick their path by context length.
void GpuOps::attention_fused(const Layer& layer, const Workspace& ws, int shortest_context, int longest_context) {
    const int requests = ws.request_count, tokens = ws.tokens_per_request, heads = spec.query_heads;
    const int key_value_heads = spec.key_value_heads, heads_per_key_value = heads / key_value_heads;
    const KeyValueLayout layout = key_value_layout(mem, spec, layer.full_index);
    const float scale = attention_scale(spec.head_dim);
    id<MTLBuffer> arena = mem.arena_buffer, table = ws.step_table;
    if (longest_context >= two_pass_from) {
        const int blocks = two_pass_blocks(gpu, longest_context, heads_per_key_value * tokens);
        assert((size_t)requests * heads * tokens * blocks <= ws.two_pass_sums.length / sizeof(float));
        const bool many_threads =
            32 * heads_per_key_value * tokens > (int)attention_long_context_blocks[0].maxTotalThreadsPerThreadgroup;
        [encoder setComputePipelineState:attention_long_context_blocks[many_threads]];
        set_buffer(encoder, {ws.query}, 0), set_buffer(encoder, {arena}, 1), set_buffer(encoder, {ws.two_pass_partials}, 3);
        set_buffer(encoder, {ws.two_pass_sums}, 4), set_buffer(encoder, {ws.two_pass_maxes}, 5);
        set_buffer(encoder, {table}, 6), set_value(encoder, layout, 7), set_value(encoder, two_pass_from, 8);
        set_value(encoder, INT_MAX, 9), set_value(encoder, blocks, 11), set_value(encoder, scale, 12);
        before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(key_value_heads, requests, blocks)
                               threadsPerThreadgroup:MTLSizeMake(32, heads_per_key_value, tokens)];
        // over every row; the one-pass kernel below then overwrites the rows that are not on this path
        [encoder setComputePipelineState:attention_long_context_combine];
        set_buffer(encoder, {ws.two_pass_partials}, 0), set_buffer(encoder, {ws.two_pass_sums}, 1);
        set_buffer(encoder, {ws.two_pass_maxes}, 2), set_buffer(encoder, {ws.attention_heads}, 3), set_value(encoder, blocks, 4);
        before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(requests * heads, tokens, 1)
                               threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
    if (shortest_context < two_pass_from) {
        [encoder setComputePipelineState:attention_short_context];
        set_buffer(encoder, {ws.query}, 0), set_buffer(encoder, {arena}, 1), set_buffer(encoder, {ws.attention_heads}, 3);
        set_value(encoder, heads_per_key_value, 4), set_buffer(encoder, {table}, 5);
        set_value(encoder, layout, 6), set_value(encoder, 0, 7), set_value(encoder, two_pass_from, 8);
        set_value(encoder, scale, 10);
        before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(requests * heads, tokens, 1)
                               threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
}

// MLX's unfused fallback (fast.cpp; use_fallback: head_dim 256, !fused_attention_fits), row 0 only
void GpuOps::attention_unfused(const Layer& layer, const Workspace& ws, int longest_context) {
    const int heads = spec.query_heads, key_value_heads = spec.key_value_heads, head_dim = spec.head_dim;
    const int heads_per_key_value = heads / key_value_heads;
    assert(ws.request_count == 1);
    const int queries = ws.tokens_per_request, keys = longest_context;
    // ponytail: MLX v0.32.4 runs fused steel attention for queries >= 2048 == keys (no prefix); not ported (chunks are
    // <= 512). Port it if a lane sends such a chunk.
    assert(!(queries >= 2048 && keys == queries));
    assert((size_t)queries * heads_per_key_value * keys * ELEM <= ws.attention_scores.length &&
           (size_t)key_value_heads * keys * head_dim * ELEM <= ws.gathered_keys.length);
    id<MTLBuffer> table = ws.step_table;
    [encoder setComputePipelineState:gather_keys_values_kernel];
    set_buffer(encoder, {mem.arena_buffer}, 0), set_buffer(encoder, {ws.gathered_keys}, 1);
    set_buffer(encoder, {ws.gathered_values}, 2), set_buffer(encoder, {table}, 3);
    set_value(encoder, key_value_layout(mem, spec, layer.full_index), 4);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(head_dim, keys, key_value_heads)
                           threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
    [encoder setComputePipelineState:scale_kernel];
    set_buffer(encoder, {ws.query}, 0), set_value(encoder, attention_scale(head_dim), 1);
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake((size_t)queries * heads * head_dim, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    // per key_value head g: scores [heads_per_key_value, queries, keys] = query keyᵀ, so scores holds one head group
    // (MLX's [heads, queries, keys] split by g; bit-exact, every row is computed alone). query is our
    // [queries, heads, head_dim]; repeat r -> head g * heads_per_key_value + r
    const int64_t query_batch_strides[2] = {0, head_dim}, key_value_batch_strides[2] = {0, 0},
                  score_batch_strides[2] = {0, (int64_t)queries * keys};
    const bool looped = keys > 4096;  // softmax(precise=True), in place (softmax.cpp)
    id<MTLComputePipelineState> softmax = softmax_kernel[looped];
    size_t threads_per_group = looped ? softmax.maxTotalThreadsPerThreadgroup : 32 * (((keys + 3) / 4 + 31) / 32);
    assert(threads_per_group <= softmax.maxTotalThreadsPerThreadgroup);
    for (int g = 0; g < key_value_heads; g++) {
        const size_t key_value_offset = (size_t)g * keys * head_dim * ELEM;
        multiply_bf16(true, {ws.query, (size_t)g * heads_per_key_value * head_dim * ELEM}, {ws.gathered_keys, key_value_offset},
                      {ws.attention_scores}, queries, keys, head_dim, heads * head_dim, head_dim, keys, query_batch_strides,
                      key_value_batch_strides, (int64_t)queries * keys);
        [encoder setComputePipelineState:causal_mask_kernel];
        set_buffer(encoder, {ws.attention_scores}, 0), set_buffer(encoder, {table}, 1);
        before_dispatch(), [encoder dispatchThreads:MTLSizeMake(keys, queries, heads_per_key_value)
                               threadsPerThreadgroup:MTLSizeMake(std::min(keys, 256), 1, 1)];
        [encoder setComputePipelineState:softmax];
        set_buffer(encoder, {ws.attention_scores}, 0), set_buffer(encoder, {ws.attention_scores}, 1), set_value(encoder, keys, 2);
        before_dispatch(), [encoder dispatchThreads:MTLSizeMake((size_t)heads_per_key_value * queries * threads_per_group, 1, 1)
                               threadsPerThreadgroup:MTLSizeMake(threads_per_group, 1, 1)];
        // attention_heads [heads, queries, head_dim] = scores value
        multiply_bf16(false, {ws.attention_scores}, {ws.gathered_values, key_value_offset},
                      {ws.attention_heads, (size_t)g * heads_per_key_value * queries * head_dim * ELEM}, queries, head_dim,
                      keys, keys, head_dim, head_dim, score_batch_strides, key_value_batch_strides, (int64_t)queries * head_dim);
    }
}

void GpuOps::pick_next_tokens(Workspace& ws, const std::vector<SampleParams>& params) {
    begin(ws);
    const int requests = ws.request_count, vocab_size = lm.out_size;
    assert(ws.tokens_per_request == 1 && requests <= ws.max_rows &&
           ws.next_token_scores.length >= (size_t)requests * vocab_size * ELEM);
    assert(params.empty() || (int)params.size() == requests);
    multiply_weights(lm, {ws.residual}, {ws.next_token_scores}, requests);
    sample_tokens({ws.next_token_scores}, {ws.next_token_ids}, vocab_size,
                  params.empty() ? std::vector<SampleParams>(requests) : params);
}

std::vector<int> GpuOps::next_tokens(const Workspace& ws) const {
    const int32_t* tokens = (const int32_t*)ws.next_token_ids.contents;
    if (on_scores) on_scores((const uint16_t*)ws.next_token_scores.contents, (size_t)ws.request_count * lm.out_size);
    return std::vector<int>(tokens, tokens + ws.request_count);
}

void GpuOps::feed_previous_tokens(Workspace& ws, id<MTLBuffer> previous_token_ids, const std::vector<int>& source_rows) {
    begin(ws);
    assert((int)source_rows.size() == ws.request_count && ws.tokens_per_request == 1);
    [encoder setComputePipelineState:feed_tokens_kernel];
    set_buffer(encoder, {previous_token_ids}, 0), set_buffer(encoder, {ws.token_ids}, 1);
    [encoder setBytes:source_rows.data() length:source_rows.size() * sizeof(int) atIndex:2];
    before_dispatch(), [encoder dispatchThreads:MTLSizeMake(source_rows.size(), 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(source_rows.size(), 1, 1)];
}

void GpuOps::sample_tokens(Buf scores, Buf output, int vocab_size, const std::vector<SampleParams>& params) {
    struct SampleRow {  // sample.metal SampleRow
        float temperature, top_p;
        uint64_t seed;
    };
    std::vector<SampleRow> rows;
    for (const SampleParams& row : params) {
        assert(row.temperature >= 0 && (row.temperature == 0 || row.rng));
        rows.push_back({row.temperature, row.top_p, row.temperature > 0 ? (*row.rng)() : 0});
    }
    [encoder setComputePipelineState:sample_kernel];
    set_buffer(encoder, scores, 0), set_buffer(encoder, output, 1), set_value(encoder, vocab_size, 2);
    [encoder setBytes:rows.data() length:rows.size() * sizeof(SampleRow) atIndex:3];
    before_dispatch(), [encoder dispatchThreadgroups:MTLSizeMake(rows.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

}  // namespace mllm
