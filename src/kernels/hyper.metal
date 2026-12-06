// Qwen4 hyper-connections (mlx_lm qwen4_exp GatedResidual and _inject): the residual is S streams of width D,
// [rows, S * D] bf16. Not MLX's graph op by op: each kernel computes in float and rounds once (checked by tolerance
// against the fp32 reference, tests/test_qwen4.mm).
#include "mlx/backend/metal/kernels/utils.h"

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

// _inject: hyper[r, s * D + d] += x[r, d] * inject[r, s], in place. Grid: (D, S, rows).
[[kernel]] void hyper_inject(device bfloat16_t* hyper [[buffer(0)]], const device bfloat16_t* x [[buffer(1)]],
                             const device float* inject [[buffer(2)]], uint3 i [[thread_position_in_grid]],
                             uint3 n [[threads_per_grid]]) {
  const size_t at = (size_t(i.z) * n.y + i.y) * n.x + i.x;
  hyper[at] = bfloat16_t(float(hyper[at]) + float(x[size_t(i.z) * n.x + i.x]) * inject[i.z * n.y + i.y]);
}
