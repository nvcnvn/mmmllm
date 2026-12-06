// Mixture of experts (mlx_lm qwen4_exp SparseMoeBlock). Checked by tolerance against the fp32 reference
// (tests/test_qwen4.mm): not MLX's ops.
#include "mlx/backend/metal/kernels/utils.h"

// The router: logits = float(x) @ float(gate)ᵀ [rows, E] (fp32, as mlx-lm casts x). A threadgroup of 8 simdgroups takes
// 8 experts (simdgroup g: expert 8 * group.x + g) for up to 8 rows (group.y), so the gate is read once per 8 rows
// and a decode step spreads over E / 8 threadgroups; lanes split the hidden size, then simd_sum (the same order for
// any row count). Grid: threadgroups (E / 8, ceil(rows / 8)), threads (256, 1).
[[kernel]] void route_logits(const device bfloat16_t* x [[buffer(0)]], const device bfloat16_t* gate [[buffer(1)]],
                             device float* logits [[buffer(2)]], constant int& hidden [[buffer(3)]],
                             constant int& experts [[buffer(4)]], constant int& rows [[buffer(5)]],
                             uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]]) {
  const int e = group.x * 8 + simd;
  const device bfloat16_t* w = gate + size_t(e) * hidden;
  for (int row = group.y * 8; row < min(rows, int(group.y) * 8 + 8); row++) {
    const device bfloat16_t* x_row = x + size_t(row) * hidden;
    float sum = 0;
    for (int i = lane; i < hidden; i += 32) sum += float(x_row[i]) * float(w[i]);
    sum = simd_sum(sum);
    if (lane == 0) logits[size_t(row) * experts + e] = sum;
  }
}

// The top K experts by logit (ids, descending; ties to the lower id) and the softmax over their logits (weights).
// One simdgroup per row: lane l holds experts l, l + 32, ...; each pick is a simd_max, then the lowest id holding it.
// E <= 256, K <= 16. Grid: threadgroups (rows), threads (32).
[[kernel]] void route_top_k(const device float* logits [[buffer(0)]], device int* ids [[buffer(1)]],
                            device float* weights [[buffer(2)]], constant int& experts [[buffer(3)]],
                            constant int& top_k [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  float score[8];
  uint taken = 0;  // bit j: expert lane + 32 j picked (or past E)
  for (int j = 0; j < 8; j++) {
    const int e = lane + 32 * j;
    score[j] = e < experts ? logits[size_t(row) * experts + e] : 0;
    if (e >= experts) taken |= 1u << j;
  }
  float picked[16];
  int picked_ids[16];
  for (int k = 0; k < top_k; k++) {
    float best = -INFINITY;
    int best_e = INT_MAX;
    for (int j = 0; j < 8; j++)
      if (!(taken >> j & 1) && (best_e == INT_MAX || score[j] > best)) best = score[j], best_e = lane + 32 * j;
    const float top = simd_max(best_e == INT_MAX ? -INFINITY : best);
    const int id = simd_min(best_e != INT_MAX && best == top ? best_e : INT_MAX);
    if (id % 32 == int(lane)) taken |= 1u << (id / 32);
    picked[k] = top, picked_ids[k] = id;
  }
  if (lane != 0) return;
  float total = 0;
  for (int k = 0; k < top_k; k++) total += exp(picked[k] - picked[0]);
  for (int k = 0; k < top_k; k++) {
    ids[size_t(row) * top_k + k] = picked_ids[k];
    weights[size_t(row) * top_k + k] = exp(picked[k] - picked[0]) / total;
  }
}

// The experts' weights: [experts, out, in] 4-bit affine, group 64, one expert after another (mlx-lm SwitchGLU).
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

// Few rows (decode): pair p = (row p / pairs_per_x, its expert ids[p]) -> y[p] = x[p / pairs_per_x] @ W[ids[p]]ᵀ, by
// MLX's qmv_fast on that expert's weights (K % 512 == 0, N % 8 == 0). pairs_per_x: top-k for gate / up (x is the
// token's row), 1 for down (x is the pair's own row). Grid: threadgroups (pairs, N / 8), threads (32, 2).
[[kernel]] void expert_qmv(const device uint32_t* w [[buffer(0)]], const device bfloat16_t* scales [[buffer(1)]],
                           const device bfloat16_t* biases [[buffer(2)]], const device bfloat16_t* x [[buffer(3)]],
                           const device int* ids [[buffer(4)]], device bfloat16_t* y [[buffer(5)]],
                           const constant int& in_size [[buffer(6)]], const constant int& out_size [[buffer(7)]],
                           const constant int& pairs_per_x [[buffer(8)]], uint3 tid [[threadgroup_position_in_grid]],
                           uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]]) {
  const int pair = tid.x;
  const size_t expert = ids[pair], weights = expert * out_size * in_size;
  qmv_fast_impl<bfloat16_t, 64, 4>(w + weights / 8, scales + weights / 64, biases + weights / 64,
                                   x + size_t(pair / pairs_per_x) * in_size, y + size_t(pair) * out_size, in_size,
                                   out_size, uint3(0, tid.y, 0), simd_gid, simd_lid);
}

// Many rows (prefill): MLX's gather_qmm_rhs over the pairs sorted by expert (mlx-lm SwitchGLU's _gather_sort), its
// tile choice (quantized.cpp gather_qmm_rhs: BM 16, BN 32, BK 32, WM 1, WN 2), aligned N and K (function constants)
instantiate_kernel("gather_qmm_rhs", affine_gather_qmm_rhs, bfloat16_t, 64, 4, 16, 32, 32, 1, 2, true)

// The pairs (row, k) sorted by expert, rows in order within one: offsets[e] = the first sorted pair of expert e,
// order[j] = the pair at sorted position j, position[p] = where pair p went. One threadgroup, thread e = expert e.
// ponytail: each thread scans all pairs twice (8k pairs at a 1024-row chunk: ~16k reads per thread); a parallel
// histogram if it shows in a prefill profile
[[kernel]] void sort_pairs(const device int* ids [[buffer(0)]], device int* offsets [[buffer(1)]],
                           device int* order [[buffer(2)]], device int* position [[buffer(3)]],
                           const constant int& pairs [[buffer(4)]], uint e [[thread_index_in_threadgroup]]) {
  threadgroup int counts[1024];
  int count = 0;
  for (int p = 0; p < pairs; p++) count += ids[p] == int(e);
  counts[e] = count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int start = 0;
  for (uint f = 0; f < e; f++) start += counts[f];
  offsets[e] = start;
  for (int p = 0; p < pairs; p++)
    if (ids[p] == int(e)) order[start] = p, position[p] = start++;
}

// sorted[j] = x[order[j] / top_k] (the token row of the pair at sorted position j). Grid: (hidden, pairs).
[[kernel]] void gather_pair_rows(const device bfloat16_t* x [[buffer(0)]], const device int* order [[buffer(1)]],
                                 device bfloat16_t* sorted [[buffer(2)]], const constant int& top_k [[buffer(3)]],
                                 uint2 i [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {
  sorted[size_t(i.y) * n.x + i.x] = x[size_t(order[i.y] / top_k) * n.x + i.x];
}

// SparseMoeBlock's sum: out[r] = bf16(sum_k weights[r, k] * expert_out[pair (r, k)]) + sigmoid(shared_gate[r]) *
// shared[r] (each product rounded to bf16 as mlx-lm's are). position: where each pair's output row is (sorted), or
// null for in order. Grid: (hidden, rows).
[[kernel]] void combine_experts(const device bfloat16_t* expert_out [[buffer(0)]], const device float* weights [[buffer(1)]],
                                const device int* position [[buffer(2)]], const device bfloat16_t* shared [[buffer(3)]],
                                const device bfloat16_t* shared_gate [[buffer(4)]], device bfloat16_t* out [[buffer(5)]],
                                const constant int& top_k [[buffer(6)]], const constant int& sorted [[buffer(7)]],
                                uint2 i [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {
  float sum = 0;
  for (int k = 0; k < top_k; k++) {
    const int pair = i.y * top_k + k, row = sorted ? position[pair] : pair;
    sum += weights[pair] * float(expert_out[size_t(row) * n.x + i.x]);
  }
  const float gate = float(bfloat16_t(1 / (1 + exp(-float(shared_gate[i.y])))));
  const float shared_part = float(bfloat16_t(gate * float(shared[size_t(i.y) * n.x + i.x])));
  out[size_t(i.y) * n.x + i.x] = bfloat16_t(float(bfloat16_t(sum)) + shared_part);
}
