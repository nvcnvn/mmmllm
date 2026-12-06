// Qwen4's QSA indexer and sparse attention (mlx_lm qwen4_exp QSAIndexer, Attention). The pages hold, per full layer,
// the raw indexer key of every token and, at each block's last token, the block key: the mean of the block's raw keys
// (fp32), k_layernorm, then RoPE at the block's first position. Checked by tolerance (tests/test_qwen4.mm).
#include "mlx/backend/metal/kernels/utils.h"

#include "table.h"

constant constexpr int D = 128;        // indexer_head_dim
constant constexpr int RATIO = 4;      // indexer_compress_ratio: tokens per block
constant constexpr int ROTATED = 64;   // partial RoPE, MLX's non-traditional halves

struct IndexerLayout {
  ulong unit;      // bytes per arena unit
  ulong raw;       // byte offset in a unit of this layer's raw keys [page_tokens, D]
  ulong block;     // ... of its block keys [page_tokens, D] (only each block's last token's row is used)
  int page_tokens, tokens, n_state;  // tokens: rows per request in this step
};

static device bfloat16_t* indexer_row(device uchar* arena, Table tb, constant IndexerLayout& l, int b, int position,
                                      ulong part) {
  return (device bfloat16_t*)(arena + ulong(tb.slot(b, position / l.page_tokens)) * l.unit + part +
                              ulong(position % l.page_tokens) * D * 2);
}

// RMSNorm (eps 1e-6) of x [D] (one per thread) then * weight, rounded to bf16, then RoPE at `position` on the first
// ROTATED values (mlx fast::rope: theta = position * base ^ (-2i / ROTATED)), rounded to bf16. 128 threads.
static float norm_rope(float x, const device bfloat16_t* weight, float position, float log2_base, uint d,
                       threadgroup float* shared, uint simd_lane, uint simd) {
  float sum = simd_sum(x * x);
  if (simd_lane == 0) shared[simd] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = shared[0] + shared[1] + shared[2] + shared[3];
  const float normed = float(bfloat16_t(x * rsqrt(sum / D + 1e-6f) * float(weight[d])));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  shared[4 + d] = normed;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d >= ROTATED) return normed;
  const uint i = d % (ROTATED / 2);
  const float theta = position * exp2(-float(i) / (ROTATED / 2) * log2_base), c = cos(theta), s = sin(theta);
  const float x1 = shared[4 + i], x2 = shared[4 + i + ROTATED / 2];
  return float(bfloat16_t(d < ROTATED / 2 ? x1 * c - x2 * s : x2 * c + x1 * s));
}

// index_qk [rows, (heads + 1) * D] -> queries [rows, heads, D] (q_layernorm, RoPE at the token's position), and the
// raw key (the last D) into the pages. Threadgroups (heads + 1, rows) of D threads.
[[kernel]] void indexer_inputs(const device bfloat16_t* qk [[buffer(0)]], const device bfloat16_t* q_norm [[buffer(1)]],
                               device bfloat16_t* queries [[buffer(2)]], device uchar* arena [[buffer(3)]],
                               const device uint* table [[buffer(4)]], constant IndexerLayout& l [[buffer(5)]],
                               constant float& log2_base [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                               uint2 groups [[threadgroups_per_grid]], uint d [[thread_index_in_threadgroup]],
                               uint simd_lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  Table tb{table};
  const int heads = groups.x - 1, row = group.y, b = row / l.tokens, t = row % l.tokens;
  if (t >= tb.n(b)) return;
  const bfloat16_t x = qk[(size_t(row) * groups.x + group.x) * D + d];
  if (int(group.x) == heads) {
    indexer_row(arena, tb, l, b, tb.pos(b) + t, l.raw)[d] = x;
    return;
  }
  threadgroup float shared[4 + D];
  queries[(size_t(row) * heads + group.x) * D + d] =
      bfloat16_t(norm_rope(x, q_norm, tb.pos(b) + t, log2_base, d, shared, simd_lane, simd));
}

// The block keys of the blocks this step completes (after indexer_inputs wrote their raw keys). Threadgroups
// (tokens / RATIO + 1, requests) of D threads.
[[kernel]] void indexer_blocks(const device bfloat16_t* k_norm [[buffer(0)]], device uchar* arena [[buffer(1)]],
                               const device uint* table [[buffer(2)]], constant IndexerLayout& l [[buffer(3)]],
                               constant float& log2_base [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                               uint d [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]]) {
  Table tb{table};
  const int b = group.y, pos = tb.pos(b), n = tb.n(b);
  const int block = pos / RATIO + group.x;
  if (!n || block >= (pos + n) / RATIO) return;
  float sum = 0;
  for (int r = 0; r < RATIO; r++) sum += float(indexer_row(arena, tb, l, b, block * RATIO + r, l.raw)[d]);
  threadgroup float shared[4 + D];
  const float key = norm_rope(float(bfloat16_t(sum / RATIO)), k_norm, block * RATIO, log2_base, d, shared, simd_lane, simd);
  indexer_row(arena, tb, l, b, block * RATIO + RATIO - 1, l.block)[d] = bfloat16_t(key);
}

// Sum over a threadgroup of 1024
static uint total(uint value, threadgroup uint* partial, uint simd_lane, uint simd) {
  value = simd_sum(value);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane == 0) partial[simd] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum(partial[simd_lane]);
}

// Exclusive prefix sum over the threads of a threadgroup of 1024
static uint before(uint value, threadgroup uint* partial, threadgroup uint* prefix, uint simd_lane, uint simd) {
  const uint in_simd = simd_prefix_exclusive_sum(value), simd_total = simd_sum(value);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane == 0) partial[simd] = simd_total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd == 0) prefix[simd_lane] = simd_prefix_exclusive_sum(partial[simd_lane]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return in_simd + prefix[simd];
}

// Per query row: its complete blocks n_complete = (position + 1) / RATIO. Up to `budget` of them: all, in order.
// Past it: the `budget` blocks with the highest sum over heads of relu(q . block key) / sqrt(D) (fp32), in block
// order (ties at the threshold: the earliest). selected [rows, budget] block ids, counts [rows].
// scores [rows, max_blocks] fp32 scratch. One threadgroup of 1024 per row.
// ponytail: scores live in a [rows, context / 4] buffer (rows * context bytes: 256 MB at a 1024 chunk and 256k);
// stream the selection over tiles if long prefill needs the memory
[[kernel]] void indexer_select(const device bfloat16_t* queries [[buffer(0)]], device uchar* arena [[buffer(1)]],
                               const device uint* table [[buffer(2)]], constant IndexerLayout& l [[buffer(3)]],
                               device float* scores [[buffer(4)]], device int* selected [[buffer(5)]],
                               device int* counts [[buffer(6)]], constant int& heads [[buffer(7)]],
                               constant int& budget [[buffer(8)]], constant int& max_blocks [[buffer(9)]],
                               uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint simd_lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  Table tb{table};
  const int b = row / l.tokens, t = row % l.tokens;
  if (t >= tb.n(b)) return;
  const int blocks = (tb.pos(b) + t + 1) / RATIO;
  device int* out = selected + size_t(row) * budget;
  if (blocks <= budget) {
    for (int i = tid; i < blocks; i += 1024) out[i] = i;
    if (tid == 0) counts[row] = blocks;
    return;
  }
  threadgroup float q[16 * D];
  for (int i = tid; i < heads * D; i += 1024) q[i] = float(queries[size_t(row) * heads * D + i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device uint* bits = (device uint*)(scores + size_t(row) * max_blocks);
  for (int j = tid; j < blocks; j += 1024) {
    const device bfloat16_t* key = indexer_row(arena, tb, l, b, j * RATIO + RATIO - 1, l.block);
    float k[D];
    for (int d = 0; d < D; d++) k[d] = key[d];
    float score = 0;
    for (int h = 0; h < heads; h++) {
      float dot = 0;
      for (int d = 0; d < D; d++) dot += q[h * D + d] * k[d];
      score += max(dot, 0.0f);
    }
    bits[j] = as_type<uint>(score / sqrt(float(D)));  // >= 0: the bits order as the floats
  }
  threadgroup_barrier(mem_flags::mem_device);
  // Each thread owns a contiguous range of blocks, so a scan over threads keeps block order
  const int per = (blocks + 1023) / 1024, first = min(int(tid) * per, blocks), last = min(first + per, blocks);
  threadgroup uint partial[32], prefix[32];
  // The largest threshold with at least `budget` scores at or above it, by bisection on the bits
  uint low = 0, high = 0x7F800000;
  while (low < high) {
    const uint middle = low + (high - low + 1) / 2;
    uint count = 0;
    for (int j = first; j < last; j++) count += bits[j] >= middle;
    if (total(count, partial, simd_lane, simd) >= uint(budget)) low = middle;
    else high = middle - 1;
  }
  uint above = 0, ties = 0;
  for (int j = first; j < last; j++) above += bits[j] > low, ties += bits[j] == low;
  const uint needed_ties = budget - total(above, partial, simd_lane, simd);
  const uint above_before = before(above, partial, prefix, simd_lane, simd);
  uint ties_before = before(ties, partial, prefix, simd_lane, simd);
  uint at = above_before + min(ties_before, needed_ties);
  for (int j = first; j < last; j++)
    if (bits[j] > low || (bits[j] == low && ties_before++ < needed_ties)) out[at++] = j;
  if (tid == 0) counts[row] = budget;
}

struct KeyValueLayout {
  ulong unit_elements;  // bf16 elements per arena unit
  int page_tokens, key_value_heads, full_layer;
};

// Attention over a query's selection: the tokens of its selected blocks, then its own partial block (positions
// RATIO * n_complete .. its own), with fp32 online softmax. Below the budget the selection is every complete block:
// plain causal attention. queries [rows, heads, 256] (normed, rotated); out [requests, heads, tokens, 256] (as
// sdpa's, before the gate). Threadgroups (key_value_heads, rows), one simdgroup per query head of the group.
[[kernel]] void sparse_attention(const device bfloat16_t* queries [[buffer(0)]], const device bfloat16_t* arena [[buffer(1)]],
                                 const device uint* table [[buffer(2)]], constant KeyValueLayout& kv [[buffer(3)]],
                                 const device int* selected [[buffer(4)]], const device int* counts [[buffer(5)]],
                                 device bfloat16_t* out [[buffer(6)]], constant int& tokens [[buffer(7)]],
                                 constant int& budget [[buffer(8)]], constant float& scale [[buffer(9)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint simds [[simdgroups_per_threadgroup]]) {
  constexpr int HEAD = 256, PER = HEAD / 32;
  Table tb{table};
  const int row = group.y, b = row / tokens, t = row % tokens, kv_head = group.x;
  if (t >= tb.n(b)) return;
  const int head = kv_head * simds + simd, heads = kv.key_value_heads * simds, position = tb.pos(b) + t;
  float q[PER], acc[PER] = {0};
  for (int i = 0; i < PER; i++) q[i] = scale * float(queries[(size_t(row) * heads + head) * HEAD + lane * PER + i]);
  const ulong key_part = (ulong(kv.full_layer) * 2 * kv.key_value_heads + kv_head) * kv.page_tokens * HEAD;
  const ulong value_part = key_part + ulong(kv.key_value_heads) * kv.page_tokens * HEAD;
  const int count = counts[row], own = (position + 1) / RATIO * RATIO;
  float m = -INFINITY, l = 0;
  for (int i = 0; i < count * RATIO + position + 1 - own; i++) {
    const int at = i < count * RATIO ? selected[size_t(row) * budget + i / RATIO] * RATIO + i % RATIO
                                     : own + i - count * RATIO;
    const ulong page = ulong(tb.slot(b, at / kv.page_tokens)) * kv.unit_elements + ulong(at % kv.page_tokens) * HEAD + lane * PER;
    float dot = 0;
    for (int j = 0; j < PER; j++) dot += q[j] * float(arena[page + key_part + j]);
    const float score = simd_sum(dot), m_new = max(m, score), rescale = exp(m - m_new), p = exp(score - m_new);
    l = l * rescale + p;
    for (int j = 0; j < PER; j++) acc[j] = acc[j] * rescale + p * float(arena[page + value_part + j]);
    m = m_new;
  }
  device bfloat16_t* o = out + ((size_t(b) * heads + head) * tokens + t) * HEAD + lane * PER;
  for (int j = 0; j < PER; j++) o[j] = bfloat16_t(acc[j] / l);
}
