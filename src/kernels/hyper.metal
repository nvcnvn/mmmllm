// Qwen4 hyper-connections (mlx_lm qwen4_exp GatedResidual and _inject): the residual is S streams of width D,
// [rows, S * D] bf16. Not MLX's graph op by op: each kernel computes in float and rounds once (checked by tolerance
// against the fp32 reference, tests/test_qwen4.mm).
#include "mlx/backend/metal/kernels/utils.h"

#include "table.h"

// hc_norm: RMSNorm of every D-wide stream (no weight), then * weight [S * D]. One threadgroup per (stream, row),
// 256 threads. Grid: (256 * S, rows).
[[kernel]] void hyper_norm(const device bfloat16_t* hyper [[buffer(0)]], const device bfloat16_t* weight [[buffer(1)]],
                           device bfloat16_t* out [[buffer(2)]], constant int& width [[buffer(3)]],
                           constant float& eps [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                           uint2 groups [[threadgroups_per_grid]], uint lane [[thread_index_in_threadgroup]],
                           uint simd_lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  const size_t start = (size_t(group.y) * groups.x + group.x) * width;
  float sum = 0;
  for (int i = lane; i < width; i += 256) {
    const float x = hyper[start + i];
    sum += x * x;
  }
  threadgroup float partial[8];
  sum = simd_sum(sum);
  if (simd_lane == 0) partial[simd] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0;
  for (int i = 0; i < 8; i++) sum += partial[i];
  const float scale = rsqrt(sum / width + eps);
  for (int i = lane; i < width; i += 256)
    out[start + i] = bfloat16_t(float(hyper[start + i]) * scale * float(weight[group.x * width + i]));
}

// down [rows, lowrank (+ S)] -> low = silu(down[:lowrank] / S) [rows, lowrank], and when down has S more columns,
// inject = 2 * sigmoid(down[lowrank:] / S) [rows, S] float. Grid: (lowrank + S or lowrank, rows).
[[kernel]] void hyper_gates(const device bfloat16_t* down [[buffer(0)]], device bfloat16_t* low [[buffer(1)]],
                            device float* inject [[buffer(2)]], constant int& lowrank [[buffer(3)]],
                            constant int& streams [[buffer(4)]], uint2 i [[thread_position_in_grid]],
                            uint2 n [[threads_per_grid]]) {
  const float x = float(down[size_t(i.y) * n.x + i.x]) / streams;
  if (int(i.x) < lowrank)
    low[size_t(i.y) * lowrank + i.x] = bfloat16_t(x / (1 + exp(-x)));
  else
    inject[size_t(i.y) * streams + i.x - lowrank] = 2 / (1 + exp(-x));
}

// mixed[r, d] = mean over streams s of sigmoid(up[r, s * D + d]) * normed[r, s * D + d]. Grid: (D, rows).
[[kernel]] void hyper_mix(const device bfloat16_t* up [[buffer(0)]], const device bfloat16_t* normed [[buffer(1)]],
                          device bfloat16_t* mixed [[buffer(2)]], constant int& streams [[buffer(3)]],
                          uint2 i [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {
  const size_t row = size_t(i.y) * streams * n.x;
  float sum = 0;
  for (int s = 0; s < streams; s++) {
    const size_t at = row + s * n.x + i.x;
    sum += float(normed[at]) / (1 + exp(-float(up[at])));
  }
  mixed[size_t(i.y) * n.x + i.x] = bfloat16_t(sum / streams);
}

// mx.tile(h, (1, 1, S)): hyper[r, s * D + d] = x[r, d]. Grid: (D, S, rows).
[[kernel]] void tile_streams(const device bfloat16_t* x [[buffer(0)]], device bfloat16_t* hyper [[buffer(1)]],
                             uint3 i [[thread_position_in_grid]], uint3 n [[threads_per_grid]]) {
  hyper[(size_t(i.z) * n.y + i.y) * n.x + i.x] = x[size_t(i.z) * n.x + i.x];
}

// _inject: hyper[r, s * D + d] += x[r, d] * inject[r, s], in place. Grid: (D, S, rows).
[[kernel]] void hyper_inject(device bfloat16_t* hyper [[buffer(0)]], const device bfloat16_t* x [[buffer(1)]],
                             const device float* inject [[buffer(2)]], uint3 i [[thread_position_in_grid]],
                             uint3 n [[threads_per_grid]]) {
  const size_t at = (size_t(i.z) * n.y + i.y) * n.x + i.x;
  hyper[at] = bfloat16_t(float(hyper[at]) + float(x[size_t(i.z) * n.x + i.x]) * inject[i.z * n.y + i.y]);
}

// PLELayer's gate (mlx_lm qwen4_exp): per stream s, g = sum_d key[s, d] * query[s, d] / sqrt(D),
// g = sign(g) * sqrt(max(|g|, 1e-6)), gated[s, d] = sigmoid(g) * value[d]. One threadgroup of 256 per (stream, row).
// Grid: threadgroups (S, rows).
[[kernel]] void ple_gate(const device bfloat16_t* key [[buffer(0)]], const device bfloat16_t* query [[buffer(1)]],
                         const device bfloat16_t* value [[buffer(2)]], device bfloat16_t* gated [[buffer(3)]],
                         constant int& width [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                         uint2 groups [[threadgroups_per_grid]], uint lane [[thread_index_in_threadgroup]],
                         uint simd_lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  const size_t start = (size_t(group.y) * groups.x + group.x) * width;
  float sum = 0;
  for (int i = lane; i < width; i += 256) sum += float(key[start + i]) * float(query[start + i]);
  threadgroup float partial[8];
  sum = simd_sum(sum);
  if (simd_lane == 0) partial[simd] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g = 0;
  for (int i = 0; i < 8; i++) g += partial[i];
  g /= sqrt(float(width));
  g = sign(g) * sqrt(max(abs(g), 1e-6f));
  const float scale = 1 / (1 + exp(-g));
  const device bfloat16_t* value_row = value + size_t(group.y) * width;
  for (int i = lane; i < width; i += 256) gated[start + i] = bfloat16_t(scale * float(value_row[i]));
}

// PLELayer's short conv and residual: window = the row's state ((K - 1) * dilation rows of normed, in its state span
// at state_off) then each token's normed row; ple = gated + silu(depthwise conv (K taps, `dilation` rows apart, the
// last on the token)); residual += ple; the state becomes the window's last rows. One thread per (channel, request).
// Grid: (C, requests). ple / residual / normed / gated: [requests, S, C].
template <int K, int dilation>
[[kernel]] void ple_conv(const device bfloat16_t* normed [[buffer(0)]], const device bfloat16_t* gated [[buffer(1)]],
                         const device bfloat16_t* w [[buffer(2)]], device uchar* arena [[buffer(3)]],
                         const device uint* table [[buffer(4)]], const constant ulong& unit [[buffer(5)]],
                         const constant int& n_state [[buffer(6)]], const constant ulong& state_off [[buffer(7)]],
                         const constant int& S [[buffer(8)]], device bfloat16_t* ple [[buffer(9)]],
                         device bfloat16_t* residual [[buffer(10)]], uint2 i [[thread_position_in_grid]],
                         uint2 grid [[threads_per_grid]]) {
  constexpr int R = (K - 1) * dilation;  // state rows
  Table tb{table};
  const int b = i.y, n = tb.n(b), C = grid.x;
  if (!n) return;
  bfloat16_t win[R + 1];
  for (int r = 0; r < R; r++)
    win[r] = *(device bfloat16_t*)(arena + tb.state_byte(b, n_state, unit, state_off + (ulong(r) * C + i.x) * 2));
  float taps[K];
  for (int k = 0; k < K; k++) taps[k] = w[i.x * K + k];
  for (int t = 0; t < n; t++) {
    const size_t at = (size_t(b) * S + t) * C + i.x;
    win[R] = normed[at];
    float acc = 0;
    for (int k = 0; k < K; k++) acc += float(win[k * dilation]) * taps[k];
    const float y = float(bfloat16_t(acc)), out = float(gated[at]) + float(bfloat16_t(y / (1 + exp(-y))));
    ple[at] = bfloat16_t(out);
    residual[at] = bfloat16_t(float(residual[at]) + float(bfloat16_t(out)));
    for (int r = 0; r < R; r++) win[r] = win[r + 1];
  }
  for (int r = 0; r < R; r++)
    *(device bfloat16_t*)(arena + tb.state_byte(b, n_state, unit, state_off + (ulong(r) * C + i.x) * 2)) = win[r];
}
template [[host_name("ple_conv_4_3")]] [[kernel]] decltype(ple_conv<4, 3>) ple_conv<4, 3>;
