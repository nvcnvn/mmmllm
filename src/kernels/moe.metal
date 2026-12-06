// Mixture of experts (mlx_lm qwen4_exp SparseMoeBlock). Checked by tolerance against the fp32 reference
// (tests/test_qwen4.mm): not MLX's ops.
#include "mlx/backend/metal/kernels/utils.h"

// The router: logits = float(x) @ float(gate)ᵀ [rows, E] (fp32, as mlx-lm casts x), then the top K experts by logit
// (ids, descending) and the softmax over their logits (weights). One threadgroup of 256 threads per row: simdgroup g
// takes experts g, g + 8, ...; lanes split the hidden size. E <= 256, K <= 16, hidden <= 4096.
// Grid: (256, rows) threads, threadgroup (256, 1).
[[kernel]] void route(const device bfloat16_t* x [[buffer(0)]], const device bfloat16_t* gate [[buffer(1)]],
                      device float* logits [[buffer(2)]], device int* ids [[buffer(3)]],
                      device float* weights [[buffer(4)]], constant int& hidden [[buffer(5)]],
                      constant int& experts [[buffer(6)]], constant int& top_k [[buffer(7)]],
                      uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint simd [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float xs[4096];
  threadgroup float scores[256];
  const device bfloat16_t* x_row = x + size_t(row) * hidden;
  for (int i = tid; i < hidden; i += 256) xs[i] = float(x_row[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = simd; e < experts; e += 8) {
    const device bfloat16_t* w = gate + size_t(e) * hidden;
    float sum = 0;
    for (int i = lane; i < hidden; i += 32) sum += xs[i] * float(w[i]);
    sum = simd_sum(sum);
    if (lane == 0) scores[e] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = tid; e < experts; e += 256) logits[size_t(row) * experts + e] = scores[e];
  if (tid != 0) return;
  // ponytail: one thread picks the top K by K scans (K * E compares, ~2k at Qwen4's 8 x 256); a parallel
  // selection if the router ever shows in a profile
  float picked[16];
  int picked_ids[16];
  for (int k = 0; k < top_k; k++) {
    int best = -1;
    for (int e = 0; e < experts; e++)
      if (best < 0 || scores[e] > scores[best]) best = e;
    picked[k] = scores[best], picked_ids[k] = best;
    scores[best] = -INFINITY;
  }
  float total = 0;
  for (int k = 0; k < top_k; k++) total += exp(picked[k] - picked[0]);
  for (int k = 0; k < top_k; k++) {
    ids[size_t(row) * top_k + k] = picked_ids[k];
    weights[size_t(row) * top_k + k] = exp(picked[k] - picked[0]) / total;
  }
}
