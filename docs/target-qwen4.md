# Qwen4-35B-A3B checklist

Target: `mlx-community/Qwen4-35B-A3B-4bit` on the M4 Pro (model_type `qwen4_moe`, 4-bit affine, group 64, 30 GB, already downloaded to `$HF_HOME` on the T5). The reference code is mlx-lm's `qwen4_exp` (`mlx_lm/models/qwen4_exp/`, already in `.venv`; upstream has since added the sparse prefill kernel). llama.cpp's `conversion/qwen4exp.py` is a second reading. Every item ends in a **Check**. An item is done only when its check passes.

What we add over mlx-lm, and why this port exists: **prefill split between the ANE and the GPU.** The ANE runs each layer's dense share. The GPU runs the routed experts, the recurrence and attention. The spike in `tools/ane_moe/` measured this at S=1024 per linear layer, with random weights: ANE ~18–20 ms next to GPU ~17 ms, against 36–42 ms GPU-only. That's up to ~2× prefill. The rest is what the engine already brings: paged KV under a RAM budget, the prefix cache with linear-state snapshots, decode that doesn't stall behind prefill, and the n-gram tables kept off the GPU.

## Decisions
- **Accuracy is measured against an fp32 forward, not against mlx-lm (user: tolerance, not bit-exact, 2026-12-06).** On this model mlx-lm's own bf16 output is far from fp32: mean KL 1.77e-2, top-1 95.3%, because MoE routing flips at near-ties (`tools/ane_moe/fp16_range.py`). Two bars:
  - **Unit checks:** cosine ≥ 0.9999 against the same module run in fp32 by mlx-lm.
  - **Whole model:** mean KL vs fp32 ≤ 1.3× mlx-lm's own KL vs fp32 on the same prompts, and top-1 vs fp32 no more than 1 point under mlx-lm's.

  We choose our own kernels for MoE, sparse attention and the hyper-connections. Qwen3.5/3.6 keep their bit-exact golden tests, and `make test` must stay green for them after every item.
- **Unit first, integration last.**
  - Every item before group 7 is checked with the weights of at most layers 0–3 (linear, linear + n-gram, linear, full) and small inputs. Those checks run in seconds and are light on CPU, but the n-gram layer reads its ~11 GB of tables.
  - Runs that stream all 40 layers one at a time go under `~/.claude/bin/res` (2 CPU, 16 GB) and the shared heavy lock. That covers the fp32 reference dumps and `fp16_range.py`.
  - The whole 35B loaded at once runs only in group 7.
  - While another session uses the CPU, build with `make -j4`.
- **The GPU path comes first, then ANE prefill.** Decode is GPU-only on any plan, and the GPU path is the baseline the ANE split is measured against. Groups 1–5 build it, group 6 adds the ANE.
- **What the ANE runs** (in fp16; the range check showed 28× headroom on real weights):
  - **Call A:** out_proj or o_proj, inject, the MLP hyper-connection, the shared expert and its gate.
  - **Call B:** inject, the next layer's attention hyper-connection, then that layer's projections. In linear layers: qkv, z, b, a. In full layers: q (with the gate), k, v, `index_qk_proj`, and the q/k norms.
  - **The router stays on the GPU in fp32.** An fp16 router raised KL vs fp32 from 2.01e-2 to 2.66e-2.
  - **Hyper-connections are written as 4 slices of 2048,** never as a reshape to [S, 4, H] with a mean: 5.3 ms against 59 ms.
  - **Weights are baked into the compiled models as fp16** (one compiled model per layer, ~3.6 GB more memory). The engine's existing weight-input route would make the GPU dequantize every layer, and the GPU is the busier side here. int8 baked weights (~1.8 GB) are a later trial.
- **The n-gram tables stay on the CPU from the start.** They are 16 hashed tables of ~10M × 128 values, ~11 GB at 4-bit, and each token reads only 16 rows.
  - The tables stay memory-mapped from the HF files and out of the GPU weights cache. The CPU hashes, gathers and dequantizes the rows into a small shared buffer.
  - Prefill gets its rows before encoding. Decode waits for them before layer 1, the n-gram layer (`ple_layer_ids: [2]` counts from 1).
  - Item 5.1 measures the stall. If it costs more than about 2% of a decode step, the tables move to the GPU.
- **Reference data:** `py/dump_qwen4_ref.py` (item 0.3) writes per-module inputs and fp32 outputs to `/Volumes/T5/cache/mllm/golden/qwen4-modules/`, which is not in git. Tests read it through `tests/golden.h`.
- **Not in this list:** the MTP head, the vision tower, and image input. They are refused with a clear error (item 5.4).

## 0. Setup and reference
- [x] Download `mlx-community/Qwen4-35B-A3B-4bit` (2026-12-06, 30 GB).
- [x] Checkpoint layout. **Check:** mlx-lm's `Model.sanitize` leaves the checkpoint's key set unchanged. That tells us whether our loader must handle n-gram row shards, a split block inject, or norms stored as `w` instead of `1 + w` (`qwen4_exp/checkpoint.py`).

  **Answer (2026-12-06):** the 2604 keys and their values come through `sanitize` unchanged; the checkpoint is already in mlx-lm's layout. The loader reads it as stored:
  - norms already hold `1 + w` (means 0.92–1.30);
  - the n-gram tables are split per head, `[10000019, 16]` uint32 (4-bit);
  - there are no hash constants, shards or block inject, so the constants are checked against mlx-lm's rebuild only;
  - the experts are stacked as `mlp.switch_mlp.*` [256, out, in];
  - conv weights are [C, K, 1];
  - only `mlp.gate` (the router) is unquantized, while even `shared_expert_gate` (1 row) is 4-bit;
  - 333 `model.vision_tower.*` keys pass through `sanitize` untouched, and the loader must skip them.
- [x] `py/dump_qwen4_ref.py`: load layers 0–3, `embed_tokens`, `hyper_connection_mixer` and `lm_head` lazily (as `fp16_range.py` does). Run mlx-lm's own modules in fp32 on these inputs:
  - a 600-token prompt as 1 chunk + 3 decode steps;
  - the same prompt as 2 chunks, so state carries across chunks;
  - a 3000-token prompt, past `indexer_budget` = 2048, + 3 decode steps;
  - a token sequence with an EOS inside it.

  For every module, dump the input, the output and the cache state:
  - the streams `h` before and after each sublayer, and each `GatedResidual`'s `(mixed, inject)`;
  - for `SparseMoeBlock`: router logits, top-8 ids and weights, the output;
  - for `GatedDeltaNet`: the output with its conv and recurrent state;
  - for `QSAIndexer`: raw keys, block keys, the selection `(tok, valid)`;
  - the `Attention` output;
  - for `NGramEmbedding`: the rows, the hash constants, cache slot 3;
  - for `PLELayer`: the output and conv state;
  - the mixer output, and the top-64 logits + logsumexp.

  **Done:** A (600 + 3 decode steps), B (2 × 300), C (3000 + 3, layer 3) and D (EOS inside) are in `$MLLM_CACHE/golden/qwen4-modules/`. They hold every key listed above, and every `test_qwen4` module and `test_ngram` read them.

  **Check:** two runs are byte-identical, and the whole script runs in under a minute.

  **Done (2026-12-06):** files A/B/C/D + meta.json, 735 MB, in 42 s, and byte-identical across two runs. The key list is in the script's docstring. The venv's mlx-lm indexer returns a dense key mask, so `sel_mask` is that mask rather than `(tok, valid)`. Cross-checks:
  - B's second chunk equals A's tokens 300–599 (cos 1.0000000), and the states after both chunks match;
  - C selects at most 2051 keys per query (2048 + the partial block);
  - the n-gram rows stay inside their table sizes.
- [x] `py/dump_qwen4_fp32.py`: stream all 40 layers one at a time (the `fp16_range.py` loop) to get the top-64 logits + logsumexp of an fp32 forward and of mlx-lm's bf16 forward. These files set the whole-model bars in group 7. **Check:** the bf16-vs-fp32 numbers for the 1024-token prompt of `fp16_range.py` come out the same (KL 1.77e-2, top-1 95.3%).

  **Done (2026-12-06), with two changes.**
  - **Teacher-forced, not greedy.** Getting mlx-lm's greedy tokens needs the whole 30 GB resident, which doesn't fit beside the other sessions. Greedy runs of two implementations also stop being comparable at the first different token. So the sequences are fixed: each chat prompt with a written answer, `p1024`, and `long4k`.
  - **4k, not 8k.** The fp32 dense-masked attention at 8k doesn't fit the 16 GB request.

  It takes 73 s. `p1024` matches `fp16_range.py` exactly (1.77e-2, max 0.366, top-1 0.9531). Results are in `fp32_ref.safetensors` and `fp32_bars.json`. The checkpoint's template adds a system turn, "Reasoning effort is set to high.", by default.

## 1. Spec and weights
- [x] `ModelSpec` gets the Qwen4 fields:
  - `hc_count`, `hc_lowrank`;
  - experts, top-k, `moe_intermediate`, `shared_intermediate`;
  - `indexer_heads`, `indexer_head_dim`, `indexer_budget`, `indexer_compress_ratio`;
  - `ngram_size`, `heads_per_ngram`, `ngram_vocab_size_base`, `ple_embed_dim`, `ple_conv_kernel`, `ple_layer_ids`;
  - `eos`, `seed` (1234 when the config has none);
  - `output_gate_type` (`sigmoid`; Qwen3.5 uses `silu`).

  Text-only M-RoPE equals plain RoPE, so `mrope_section` is read and ignored. **Check:** `test_spec` gets every field from the Qwen4 `config.json`, and the 0.8B / 9B / 27B specs stay unchanged.

  **Done:**
  - `spec.family` ("qwen3_5" | "qwen4") selects the program (`program.mm program_of`). `GpuOps` refuses Qwen4 until group 4.
  - The fields use the C++ names: `hyper_streams`, `hyper_lowrank`, `experts`, `experts_per_token`, `expert_intermediate`, `shared_expert_intermediate`, `indexer_*`, `ngram_*`, `ple_*`, `eos`, `output_gate`.
  - `ple_layers` counts from 0.
  - `rms_norm_eps` (1e-6) and RoPE (θ 1e7, 64 of 256 dims) equal Qwen3.5's, so `gpu.h:101`'s ponytail stays.
- [x] Weights: load the Qwen4 tensor names:
  - `attn_hyper_connection`, `mlp_hyper_connection`, `hyper_connection_mixer` (there is no final norm);
  - `mlp.gate`, the router, which is bf16 and not quantized;
  - `mlp.switch_mlp.{gate,up,down}_proj` stacked as [E, out, in];
  - `shared_expert`, `shared_expert_gate`;
  - `self_attn.indexer.*`, `ple.*`, and the untied `lm_head`.

  The GPU weights cache skips `vision_tower`, `mtp` and `ple_embedding.ngram_embedding.*`. **Check:** `test_weights` with `MLLM_MODEL=…Qwen4…`: every tensor the model reads is present with mlx-lm's shape. The weights cache holds no n-gram tables and is ~19 GB. A hash of a sample of tensors matches Python.

  **Done:**
  - `memory.mm` `gpu_reads(spec, name)` keeps `language_model.*` for 3.5 and, for Qwen4, everything but the vision tower, MTP and n-gram tables. Qwen4's checkpoint has no `language_model.` prefix.
  - The `-v3` suffix stays, because no older Qwen4 cache exists to invalidate.
  - The existing `MERGED` chains apply as they are: in_proj qkv/z/b/a, and q/k/v. The shared expert's gate/up isn't merged.
  - `test_weights`, checked against `py/dump_qwen4_ref.py`'s `weights.json`: 2223 tensors, 19.7 GB, the 48 n-gram tensors left out, and the sampled hashes equal after GPU read-back. The first run writes the cache in 2 minutes.

## 2. Memory and budget
- [x] KV unit: each full layer holds K/V (2 heads × 256) plus the indexer's raw key and block key (128 + 128 per token). That's ~25 KB per token over 10 layers. **Check:** `test_memory`: `kv_offset` and the new `indexer_offset` ranges are disjoint and fit inside the unit. A write followed by a read through the offsets round-trips. The Qwen3.5 offsets stay byte-identical.

  **Done:** `Memory::indexer_offset(full_layer, block_key, token)` follows all K/V. The unit is 800 KiB for 32 tokens (25 KiB/token). `test_memory`'s Qwen4 check: sizes by hand, no overlap, and the Qwen3.5 golden layout unchanged.
- [x] State slot: conv + delta for each linear layer, as today. The n-gram layer adds its short-conv state ((k−1)·dilation = 9 rows × 8192 bf16) and the last 2 tokens. **Check:** `state_units_of` matches a hand count, and `test_memory_fuzz` passes; mirror the Sim if admit/snapshot changes.

  **Done:** `Memory::ple_state_offset(layer)` follows every linear layer's state; `ple_conv_bytes` is 147 KiB. The slot is 79 units (63 MB, nearly all of it the 30 recurrent states). `test_memory_fuzz` passes unchanged, because the Sim sees only unit counts.
- [x] Workspace for chunk 1024 × max batch:
  - the streams, 4 × hidden wide;
  - the MoE buffers: router logits (fp32), top-8 ids and weights, per-expert row lists, expert outputs;
  - the indexer's scores and selection;
  - the n-gram rows (filled by the CPU) and the PLE buffers.

  **Check:** with the Qwen4 spec, nothing allocates after `freeze()` (the existing assert), and the test prints the workspace size.

  *Moved to group 4.* The buffers are added with the kernels that use them (group 3), and the no-allocation check runs once the Qwen4 path allocates (item 4.1).

  **Done:**
  - `test_qwen4 workspace` allocates the engine's three workspaces at chunk 1024, batch 16, 32k: **1044.8 MiB**. The indexer's scores are 32 MiB of that.
  - It then calls `freeze()`, and every other module runs frozen: nothing allocates.
- [x] Budget: `src/budget.h` counts the GPU weights (~19 GB), the ANE's compiled weights (~3.6 GB when ANE prefill is on), and ~25 KB of KV per token. The n-gram tables are file-backed and stay out of the budget. **Check:** `test_budget`: a 64 GB machine gets the expected `max_ctx`, and a 24 GB machine refuses with a message that names the model size.

  *Moved to group 4.* `workspace_estimate` mirrors the workspace buffers by hand, so it waits for item 2.3. The weights side already works: the engine's weights bytes are the cache's tensors, 19.7 GB, without the n-gram tables.

  **Done:**
  - `workspace_estimate` adds the streams and the hyper-connection, indexer, n-gram and MoE buffers per row: 1075.8 MiB, 3% above the measured size.
  - `fit()` (main.mm) counts weights with `gpu_reads`. Qwen4's names have no `language_model.` prefix, so the old count would have read 0.
  - The big defaults (12 GiB arena, 32k) now go by weights > 8 GB, not by a 2 MiB unit: Qwen4's unit is 800 KiB.
  - `test_budget`: this Mac keeps 12 GiB / 32k. A 24 GB Mac refuses with "this model needs 20.2 GB … (weights 19.70 GB …)" and suggests the 9B.
  - The ANE surfaces' estimate for Qwen4 waits for group 6.

## 3. GPU kernels and `GpuOps`, one module at a time
Each module becomes a `GpuOps` op for one step kind (`program.h` `Op`), so `GpuOps` doesn't branch on the model. The model's layer order lives in `program.mm` (item 4.1, docs/models.md).
Each check runs the module alone on the dumped input (item 0.3) with the real layer weights. It compares against the fp32 output and needs cos ≥ 0.9999. Where the module is a matmul, it prints the time next to `tools/roofline.py`'s bound. The checks live in `tests/test_qwen4.mm`, one `run_<module>()` per item, each runnable alone through `argv[1]`.
- [x] **Hyper-connections** (`GatedResidual` + `_inject`, and the final mixer):
  - an RMSNorm per 2048-wide group of the streams;
  - one matmul down to 256 + 4;
  - `silu(x / 4)`, the up-projection, then `sigmoid`;
  - the weighted mean over the 4 streams;
  - `inject = 2·sigmoid(down[256:] / 4)`.

  **Check:** both connections of layers 0 and 3, and the mixer, at 1, 8 and 600 rows.

  **Done:**
  - Ops: `GpuOps::hyper_mix(i, mlp)`, `hyper_inject(mlp)` and `mix_final_streams`.
  - Kernels in `src/kernels/hyper.metal`: the norm, the gates, the mix and the inject. Each computes in float and rounds once.
  - Shapes the 4-bit matmul didn't take before: down projects to 260 outputs (N % 8 ≠ 0) and up has an input width of 256 (K % 512 ≠ 0). Both go to `qmv_wide`, even for one row.
  - `GpuOps` now loads weights by which tensors exist (with or without the `language_model.` prefix, norms or hyper-connections, dense MLP or not), not by family.
  - Workspace: `residual` is `hyper_streams × hidden` wide.
  - `tests/test_qwen4.mm hyper`: every check is at cos ≥ 0.99989, mixed ≥ 0.999993, at 1, 8 and 600 rows.
- [x] **Router:** fp32 logits from the bf16 gate, top-8, then a softmax over the picked 8. **Check:** the picked set equals the reference except where a swapped pair's logits are within 1e-3 (count and print those). The weights are within 1e-3.

  **Done:**
  - `GpuOps::route(i)`, the `route` kernel in `src/kernels/moe.metal`: one threadgroup per row, fp32 logits, top-8 by a scan, softmax.
  - `test_qwen4 router`, layers 0 and 3 at 1, 8 and 600 rows:
    - logits are at cos 1.0000000;
    - 7 of 9,600 picks differ from the reference, all near-ties (≤ 1e-3 of logit);
    - weights are at cos ≥ 0.9999999, max |diff| 2.5e-4.
- [x] **Experts:** (correctness done; speed waits for the GPU)
  - decode: gather-qmv over the 8 picked experts per row, for 1–16 rows;
  - prefill: group the rows by expert and run gather-qmm;
  - then SwiGLU, the weighted sum, and the shared expert scaled by `sigmoid(shared_expert_gate)`.

  Start from the vendored `affine_gather_qmv` / `affine_gather_qmm_t`. mlx-lm's runs at only ~3 TFLOPS at S=1024, and experts are the GPU's largest share in the ANE split, so this kernel sets prefill speed. **Check:** the `SparseMoeBlock` output of layers 0 and 3 at 1, 8 and 600 rows. Print the decode time next to (active-expert bytes / bandwidth), and the prefill TFLOPS.

  **Done (correctness):**
  - Op: `GpuOps::experts(i)`.
  - Under 64 pairs (row × pick) it uses `expert_qmv`: MLX's `qmv_fast` on each pair's expert, with the pairs in order.
  - From 64 pairs, as mlx-lm's `do_sort`, it uses `sort_pairs` (offsets, order and position per expert), then `gather_pair_rows`, then MLX's `gather_qmm_rhs` (BM 16, BN 32, BK 32).
  - `combine_experts` does the weighted sum plus the sigmoid-gated shared expert. The shared expert runs on the existing `multiply_weights`.
  - `test_qwen4 experts`, on the reference's picks: cos ≥ 0.99988 at 1, 8 and 600 rows, layers 0 and 3.
  - **Speed is still open** (cold-cache times, not benchmarks): 0.14–0.19 ms at 1 row, 1.3–2.4 ms at 8 rows, 15–21 ms at 600 rows.
    - 8 rows looks slow on the sorted path: 64 pairs, mostly 1-row tiles, and a one-threadgroup sort. Try `expert_qmv` up to 16 rows.
    - Prefill: measure TFLOPS against the roofline once the GPU is free.
- [x] **Gated DeltaNet with Qwen4 shapes:** 16 key / 32 value heads of 128, and a `sigmoid` output gate (a new variant of `normalize_and_gate`). **Check:** the output, conv state and recurrent state of layer 0, after one chunk, after 2 chunks, and after each decode step.

  **Done:**
  - `precise_sigmoid_gate` follows `output_gate_type`; the normalize_qk eps is the same as 3.5's.
  - `start_layer` skips `attention_norm` when there is none, because `hyper_mix` wrote the input.
  - New step `output_projection(i)`: `o_proj` alone, which `hyper_inject` then adds.
  - `test_qwen4 gdn` (A: 600 + 3 decode steps; B: 2 × 300): outputs ≥ 0.99998, conv state ≥ 0.999998, recurrent state ≥ 0.99997.
- [x] **Full attention with Qwen4 shapes:** 16 query / 2 KV heads, head_dim 256, the gate inside `q_proj`, RoPE on 64 of 256 dims with θ = 1e7. Context ≤ 2048, so this is plain causal attention. **Check:** layer 3's `Attention` output and K/V pages on the 600-token prompt, prefill and decode.

  **Done:** it needed no new kernel, since Qwen3.5's full attention has the same structure. `test_qwen4 attention` (A and B, as above): outputs ≥ 0.99996, K/V pages ≥ 0.99999.
- [x] **QSA indexer:** (as read in mlx-lm: the cache holds only the raw keys, `index_qk_proj`'s last 128 with no norm and no RoPE. Each call pools every complete block (the mean of 4, in fp32), then applies `k_layernorm`, then `block_rope` with scale 4, i.e. at the block's first token. Queries get `q_layernorm`, then RoPE at their own position. Storing the pooled block key once its block completes is our optimization, and it must equal the re-pooled key.)
  - `index_qk_proj`, then the q/k layer norms;
  - RoPE: queries at their own position, block keys at the block's first token (offset − 3, as in `_update_cache`);
  - the raw keys go into the pages;
  - each block key (the mean of 4 raw keys → `k_layernorm` → RoPE) is stored at the block's last row;
  - scoring is the sum over heads of `relu(q·k)` / √128, over complete blocks only;
  - the selection is the top 512 blocks plus the query's own partial block.

  **Check:** below 2048 tokens of context nothing is selected. On the 3000-token prompt the selected blocks overlap the reference ≥ 99% for every query (print the near-ties), for prefill rows and decode steps.

  **Done:** `src/kernels/indexer.metal`.
  - `full_attention_inputs` also projects `index_qk` when the layer has the weights, on the merged one-row path too.
  - `indexer_inputs`: queries (norm + RoPE), raw keys into the pages.
  - `indexer_blocks`: the block keys this step completes, stored at each block's last row.
  - `indexer_select`: a row with at most 512 complete blocks takes them all, which equals the reference's mask because invisible blocks are never picked. Past 512 it takes the top 512 by fp32 score: bisection on the score bits, ties to the earliest, in block order.
  - So the selection depends only on the row's own position, not on the call's length.
  - `test_qwen4 indexer` (C: 3000 tokens as 5 × 600, then 3 decode steps):
    - 952 rows past the budget, worst overlap 510 of 512;
    - raw keys at cos 0.999998.
- [x] **Sparse attention:** decode gathers the selected (k+1)·4 positions from the pages and runs SDPA with the `valid` mask. Prefill uses indexed attention over each query's selection; compare with upstream mlx-lm's `kernels/sparse_attention.py`. **Check:** layer 3 on the 3000-token prompt reaches cos ≥ 0.999, prefill and decode. Time it against dense attention at 3000 and 32k tokens of context (random K/V for 32k).

  **Done (correctness):** the step kind `sparse_attention(i)`.
  - Kernel `sparse_attention`: one threadgroup per (KV head, row), one simdgroup per query head, fp32 online softmax over the selected blocks' tokens plus the row's own partial block.
  - It replaces dense attention only when some row is past the budget.
  - Outputs at cos ≥ 0.99997 for prefill chunks and decode steps.
  - `test_qwen4 batch`: decode steps holding requests at different positions (600, 300 and, at layer 3, 3000 past the budget, so dense and sparse rows share a step). Every row is at cos ≥ 0.99998 for Gated DeltaNet, the n-gram layer and QSA attention.
  - `test_qwen4 long_context`: C in 1024-row chunks is at cos ≥ 0.99997. At a 15k context (C's inputs tiled), the selection equals the CPU's top 512 (512 of 512) and attention is at cos 0.999999 vs fp64, for prefill rows and a decode step.
  - **Not yet:** the timing against dense at 3000 / 32k waits for the GPU go-ahead.
  - The prefill kernel reads K/V once per query, with no tiling across queries. Fine for decode; for prefill past 2k, timing will tell.
- [x] **N-gram embedding (CPU):**
  - the hash constants: splitmix64 multipliers, and table sizes that are the first primes after `ngram_vocab_size_base`;
  - the EOS shift (`_ngram_tokens`) and the XOR-mod hash;
  - 16 row lookups from the memory-mapped tables, dequantized to bf16.

  **Check:** the constants equal mlx-lm's `_mults` / `_sizes`, and the checkpoint's `layer_multipliers` if it stores one. Hashed row ids match exactly, the EOS sequence included. The embedding reaches cos ≥ 0.9999. A plain C++ test: no GPU, one thread, under 1 s.

  **Done:** `src/ngram.{h,cpp}` `NGram`:
  - `rows(history, tokens)` updates the history (the last 2 tokens) as it goes.
  - `embed(rows)` dequantizes the 4-bit rows from the checkpoint's files, memory-mapped.
  - `tests/test_ngram`:
    - multipliers and sizes equal mlx-lm's;
    - rows are exact: D (eos inside) and A (600 tokens + 3 decode calls, history carried over), 9,688 rows;
    - embeddings are at cos 1.0000000.
  - Time is 0.03 s warm but **7 s cold**: 9.7k random rows at ~0.7 ms each from the T5 (USB). For item 5.1:
    - a cold 1024-token prefill would wait ~11 s on the tables, and a cold decode step ~11 ms;
    - read the rows in parallel or prefetch them (queue depth), or keep the tables on the internal SSD;
    - measure the hit rate once real chats run.
- [x] **PLE layer (GPU part):**
  - `key_proj` / `value_proj`;
  - the grouped `norm_key` / `norm_query`;
  - the gate: `sign(g)·√max(|g|, 1e-6)`, then a sigmoid;
  - a depthwise conv (k = 4, dilation 3) over its 9-row state, then SiLU, then the add.

  **Check:** layer 1's `PLELayer` output and conv state, after one chunk, after 2 chunks, and per decode step.

  **Done:** `GpuOps::ple(i)`, reading `ws.ngram_embedding` (written by the CPU):
  - `key_proj` / `value_proj`;
  - `normalize_streams`, the `hyper_norm` kernel, for `norm_key` / `norm_query` / `norm_conv`;
  - `ple_gate`;
  - `ple_conv_4_3`: dilation 3, a 9-row window in the state slot, then `residual +=`.

  `test_qwen4 ple` (A and B): outputs ≥ 0.999993, conv window ≥ 0.999997.

## 4. Layer and stack (GPU)
- [x] Qwen4's program in `program.mm` (docs/models.md has the sketch):
  1. n-gram (layer 1 only);
  2. `attn_hyper_connection`, then linear or full attention, then inject;
  3. `mlp_hyper_connection`, then MoE, then inject.

  The embedding is tiled to 4 streams. After the last layer come the mixer and `lm_head`. **Check:** with only layers 0–3 loaded, run the 600-token and 3000-token prompts. Each layer's streams reach cos ≥ 0.999 against the fp32 dump.

  **Done:** `qwen4()` in `src/program.mm`.
  - New step kinds: `embed_streams`, `attention_hyper_mix` / `mlp_hyper_mix`, `output_projection`, `attention_inject` / `mlp_inject`, `route`, `experts`, `mix_final_streams`; `ple` and `sparse_attention` are arena kinds.
  - `mix_final_streams` writes `ws.residual`, where the LM head reads.
  - `test_qwen4 stack` runs the program through layers 0..k (k = 0..3), with the n-gram rows from `NGram`, over 600 tokens then 3 decode steps: every layer's streams are at cos ≥ 0.99991.
  - The 3000-token run stays at layer level (`indexer`): C only dumps layer 3.
  - Not yet: the ANE lane's weight/arena split for Qwen4. Segment i holds `ple` before the attention block, and the MoE (`route`, `experts`) splits the weight run. That's group 6.

## 5. Lanes, engine, caches, chat (GPU)
- [x] **N-gram CPU handoff in decode:**
  - the GPU signals a shared event after sampling;
  - the CPU hashes and fills the rows for every batch row, then signals back;
  - the step's command buffer waits only before layer 1.

  **Check:** a lane test with the 4-layer stack: the rows the CPU filled for each step equal the rows for the tokens the GPU picked. Print the wait per step in µs (p50 / p99), with a cold and a warm page cache.

  **Done:** `embed_ngrams` (lanes.mm) keeps a request's last 2 tokens in its state span, after the PLE window and stored ^ eos, so a zeroed slot reads as eos.
  - Prefill hashes a chunk at submit.
  - Decode hashes rows with a known token at submit. For a row fed on the GPU, a listener on `event` (step N done) hashes it, then sets `ngram_event` = N + 2.
  - Step N + 1 splits its encoder before `ple` (fence plus `encodeWaitForEvent`), so layer 0 runs meanwhile.
  - Speculative decoding and ANE prefill refuse n-gram models.
  - `test_qwen4 lanes`: the spec cut to layers 0–3, a real prefill lane plus a decode lane, 6 steps, 2 in flight. A second request joins at step 2 with a known token, so one step mixes a known and a fed row. All 10 rows' embeddings equal the CPU's for their tokens, byte for byte.
  - **Not yet:** the wait per step in µs, cold and warm. It needs full-model decode, so it moves to group 7's speed item.
- [x] **Prefix cache:** a snapshot holds the n-gram state (short-conv rows plus the last 2 tokens) alongside the linear states. The indexer keys live in the pages, so they're cached already. **Check:** `test_prefix_cache` with the Qwen4 spec: a resumed sequence has the same state bytes and pages as a fresh run of the same tokens.

  **Done:** no engine change was needed. The n-gram history and the PLE window live in the state units, which a snapshot copies (`Engine::start_state`); the indexer keys live in the pages.
  - `test_qwen4 cache` does it at lane level on layers 0–3: B resumes from a copy of A's state units and A's first 10 pages, then both prefill the same 280 tokens.
  - State and new pages are equal byte for byte, and the history holds the last 2 tokens.
  - The engine-level `test_engine_cache` with the 35B waits for group 7 (full model).
- [x] **Chat template:** by default the template adds a system turn, "Reasoning effort is set to high." It's still ChatML (`<|im_start|>`/`<|im_end|>`), with `<think>` on by default. New: `enable_thinking`, `reasoning_effort` (`off` conflicts with `enable_thinking=true`), and `preserve_thinking` (default true: past reasoning stays in the history, which fits g17's token history). **Check:** `test_tokenizer`: `encode_chat` ids equal transformers' `apply_chat_template` ids from the checkpoint's jinja, for the 3 chat prompts with thinking on and off.

  **Done:** `Tokenizer::encode_chat(messages, effort)` and `continue_chat(..., effort)`. The format is chosen when the checkpoint's `chat_template.jinja` has the effort turn. It renders the effort system turn, `<think>reasoning</think>` with no newlines, every past turn's reasoning kept, and `<think></think>` at effort `off`.
  - Qwen4's tokenizer has no normalizer, so NFC is skipped for it.
  - `py/dump_qwen4_chat.py` writes transformers' `apply_chat_template` ids. `test_tokenizer`: 16 strings plus 15 chats (the golden 5 × high / off / low) equal them, and `continue_chat` equals `encode_chat` of the whole chat.
  - The CLI and server pass the default `high`. A per-request effort in the API waits until someone asks for it.
- [x] **Refuse the MTP / speculative path and image input for Qwen4.** **Check:** each exits with one clear message and doesn't crash.

  **Done:**
  - `spec::load` refuses an MTP head (`MLLM_DRAFT`) for a model with an n-gram layer.
  - `fit()` refuses `--prefill ane` before loading anything.
  - Each prints one line and exits 1 (tried with `mllm generate`).
  - Image input was already refused for every model: the server accepts only text parts, and the CLI takes text.
  - Behind those, `DecodeLane` and `PrefillLane` throw too, so library users are covered.

## A. Shared ANE backend: the private framework (the 27B first, then group 6)

Decided 2026-12-11 (user: one ANE subsystem for both models). The ANE backend moves from Core ML to the private
framework ([ane-private.md](ane-private.md): ~124 GB/s weight reads, 17.8 TFLOPS against Core ML's best 14.4): MIL
and weight blobs built in C++ at load time, no coremltools. The 27B gets it first, since its engine path exists and
has a baseline; group 6 then builds Qwen4's calls A and B with the same builder instead of `py/mmmllm/ane.py`. Today: `src/ane.mm` (Core ML, every weight an input, the GPU dequantizes 4-bit -> fp16 surfaces
per layer), blocks from `py/mmmllm/ane.py` (`_build`: 4 kinds x S 512 / 1024, Cin <= 1024 x Cout <= 4096 pieces).
Baseline (27B, M4 Pro): block 82.5 ms at S 1024 (~9.5 TFLOPS); `mllm bench` prompt 1024 / 4096: 157 / 191 tok/s vs
GPU 136 / 131; decode with a 2048 prefill alongside 12.1 tok/s; peak 19.7-19.9 GB.
All timings under the heavy lock (`/Volumes/T5/cache/heavy`), 27B runs one at a time. Measured numbers go in
[ane-private.md](ane-private.md); losing routes are deleted, not kept as flags.

### A1. Measure (tools only, no engine change)
- [x] **Multi-input requests.** maderix/ANE reports error 0x1D for requests with more than one input and packs all
  inputs into one. The 27B block has ~15 inputs (x, o, weight matrices, norm scales). **Check:** a tool evaluates a
  graph with 3+ IOSurface inputs (and 2+ outputs) through `_ANERequest` and matches a CPU reference; if it fails, the
  packing that works, with its cost. Done: works unpacked
  (`tools/ane_block.m multi`: 3 inputs, 3 outputs, rel err ≤ 6.6e-4 vs CPU over 3 runs); 0x1D was surface sizing. Bind by name:
  the load reply sorts inputs and outputs by name.
- [x] **27B block, weights as inputs, through the private framework.** MIL text generated in C++ (a port of `_build`'s
  graph: same pieces, RMSNorm as layer_norm over [x, -x], same outputs) for the 4 kinds at S 512 / 1024, Qwen3.6-27B
  shapes. **Check:** on the same random inputs, output vs the Core ML block from `ane.py build` (max rel err and cos
  per output, fp16-level); time per block vs 47.4 / 82.5 ms at S 512 / 1024. Done (`tools/ane_block.m block`): all 4 kinds x
  2 sizes bit-identical to Core ML (rel err 0, cos 1); 46.8-47.5 / 83.3-84.4 ms at S 512 / 1024 vs Core ML's
  82.1-82.4 ms at 1024 for the same block in the same process (review): ~9.4 TFLOPS either way.
- [x] **Same block, baked fp16 weights** (the ceiling for this graph; one layer's ~730 MiB). **Check:** time; ANE
  wired memory per layer (`footprint` / `vmmap` of the process and `aned`). Done: 27.3-27.9 / 54.2-56.2 ms at S 512 /
  1024 (~14.3 TFLOPS, 1.5-1.7x weights as inputs), bit-identical to Core ML; memory: the process holds no copy, aned
  RSS flat, system wired +0.47 GB a layer (noisy; aned unreadable without root).
- [x] **Exact MLX 4-bit, baked.** The compiler takes only per-row scales: each 64-input block becomes a row of a
  grouped conv (uint4 data, per-row fp16 scale, no offset), the groups are summed, and MLX's bias is a separate
  [Cout, Cin/64] matmul on the input's 64-blocks' sums. Weights come from the weights cache unchanged (no
  re-quantizing). If it holds, it also replaces Qwen4's fp16 baked weights (3.6 -> ~1 GB). **Check:** a small unit test: the block's dequantized weight equals MLX's dequant exactly (CPU);
  the 27B block's output vs the fp16-baked block (same tolerance as above); time; wired memory per layer (expect
  ~0.23 GB, the 4-bit size). Done, loses: exact (`ane_block q4check`: 0 of 1.22 G weights
  differ; 535 of 751 M scales are fp16 subnormals, error <= 3e-8), cos >= 0.99999 vs fp16 baked, but 184-190 / 370-387
  ms at S 512 / 1024, 6.5-7x slower than fp16 baked (the per-block partial sums leave the conv); ~0.42 GB a layer.
- [x] **Compile and load cost.** Per block kind with weights as inputs; per layer when baked (64 layers); whether a
  second process reuses compiled programs (aned cache) and how long a warm load takes; the ~119-compiles-per-process
  limit against 64 layers x 2 chunk sizes. **Check:** numbers recorded; a route that needs > 119 compiles has a
  workaround (e.g. one model, several procedures; or chunk 512 via padding to 1024). Done: weights as inputs 8 programs,
  ~45 s cold once, then 5-20 ms each from aned's cache (check `compiledModelExists`: compileWithQoS ignores the cache);
  baked ~6.5 s (fp16) / ~6 s (4-bit) a layer cold, 2.75 / 0.4 s warm. The limit is 122 *loaded* programs (not
  compiles); 64 x 2 fits as one program per layer with two procedures (`ane_block procedures` PASS; 122 of 130
  two-procedure programs stay loaded: a program counts once).
- [x] **Decision.** Weights-as-inputs (private), baked exact 4-bit, or stay on Core ML; with GPU sharing the matmuls
  (~285 tok/s *estimate* for a lone 4096 prompt) noted but not built. **Check:** decision with the numbers in ane-private.md; the
  losing tool code deleted. Done: **the engine stays on Core ML** (user, 2026-12-11): with weights as inputs the
  private framework gives the 27B no speed over Core ML (83-84 vs 82.5 ms, bit-identical); baked fp16 is 1.5x faster
  but ~48 GB; exact 4-bit 4.5x slower (tool code deleted). The private framework's baked fp16 blocks stay as group
  6's fallback.

### A2. Engine (27B): stopped 2026-12-11
The user stopped it after A1: through the private framework the 27B block with weights as inputs runs as fast as
on Core ML (83-84 vs 82.5 ms), and the faster baked fp16 (~55 ms) doesn't fit (~48 GB). Moving the engine would only
remove coremltools and the Python build step. The plan is in Later.

## 6. ANE prefill
- [ ] **Block builder:** `py/mmmllm/ane.py` builds Qwen4's call A and call B per layer from the real weights. It starts from `tools/ane_moe/build.py`, with the router left out and the slices as decided above. Weights are fp16 dequantized from the 4-bit checkpoint, baked in. If Core ML's calls miss the times below, the private framework's fp16-baked blocks are the fallback (`tools/ane_block.m`, A1: ~14.3 TFLOPS on the 27B block). A full-attention layer's call B emits q (with the gate), k, v and the indexer's q/k. **Check:**
  - the GPU's fp16 emulation (`fp16_range.py`'s `emulated_layer`) and the compiled model agree at cos ≥ 0.9999 on layers 0–3;
  - `ane_time.swift` gives ≤ 9 ms (A) and ≤ 11 ms (B) at S=1024 for a linear layer;
  - the build is cached under `<cache>/ane/<model_key>/`.
- [ ] **Full-attention layer timing**, which the spike didn't measure: call B with q/k/v + indexer at S=1024, and the GPU's share (RoPE, attention over the prefix + chunk, the indexer's top-k once past 2048 tokens). **Check:** both are printed next to the linear layer's, and the pipeline estimate in item 6.4 uses them.
- [ ] **`AneOps` for Qwen4:** 2 calls per layer with IOSurface I/O, as `src/ane.mm` already does for the 27B. Streams are fp16 IOSurfaces that both units read and write. The GPU reads fp16 inputs and writes its outputs (experts + shared sum, attention or recurrence output) as fp16 for the next ANE call. **Check:**
  - with layers 0–3, the ANE prefill's streams reach cos ≥ 0.999 vs the fp32 dump, no worse than the GPU path's;
  - the 3 chat prompts' first tokens equal the GPU path's except at near-ties.
- [ ] **Pipeline:** two chunks in flight (the g11 scheme), so the ANE runs chunk k's call A/B while the GPU runs chunk k+1's experts and recurrence. Tails under 256 tokens stay on the GPU, as today. **Check:** in `tools/long_ctx.mm`-style timing with all 40 layers, measure prefill tok/s for 4k and 16k prompts, ANE split vs GPU-only, plus the idle time per unit. Target ≥ 1.6×. If it's under 1.3×, write down why and stop here.
- [ ] **Decode with an ANE prefill running alongside:** **Check:** decode tok/s of a running request while another request's 16k-token prefill runs, ANE split vs GPU-only prefill (the 27B went from 3.3 to 12.1 tok/s).
- [ ] **Routing histogram** (decides "some routed experts baked on the ANE" in Later; user, 2026-12-11): expert hit
  counts per layer from the GPU router on chat0..2, p1024 and long4k, all 40 layers (heavy lock, `res run`).
  **Check:** per layer, the share of routed tokens the top 8 / 16 / 32 experts take, and how much the top set
  changes between prompts. If the top 16 take >= 30% in most layers and the ANE has idle time in the pipeline
  (item 6.4), move that Later item into this group with its numbers; else write the numbers there and leave it.

## 7. Integration (last, heavy: `res run` + the shared heavy lock)
- [x] **Bars** (item 0.4, teacher-forced, mlx-lm bf16 vs fp32, full-vocabulary KL / top-64 + bucket KL):

  | sequence | tokens | mean KL | top-64 KL | max KL | top-1 | **bar: KL ≤** | **bar: top-1 ≥** |
  |---|---|---|---|---|---|---|---|
  | chat0 | 184 | 6.88e-2 | 6.30e-2 | 1.10 | 0.891 | 8.9e-2 | 0.881 |
  | chat1 | 98 | 6.41e-2 | 5.68e-2 | 0.71 | 0.867 | 8.3e-2 | 0.857 |
  | chat2 | 180 | 1.75e-2 | 1.61e-2 | 0.24 | 0.928 | 2.3e-2 | 0.918 |
  | p1024 | 1024 | 1.77e-2 | 1.54e-2 | 0.37 | 0.953 | 2.3e-2 | 0.943 |
  | long4k | 4096 | 9.86e-3 | 8.85e-3 | 0.68 | 0.964 | 1.3e-2 | 0.954 |

  The C++ side computes the top-64 + bucket KL from `ids` / `logits` / `lse` (as `tests/test_batch.mm` does), and its bar is 1.3× that column. Comparing like this needs the engine to return logits for every position of a forced token sequence: prefill with all-position logits, or decode with forced tokens. That comes before item 7.2.
- [x] **Short context, GPU path:** chat0..2 and p1024 teacher-forced, decoded at B = 1 and B = 8, compared with the fp32 logits. **Check:** meets the bars.

  **Done (2026-12-06), `tests/test_qwen4_model.mm`:** all 40 layers through the real PrefillLane (512-token chunks, as the CLI) and DecodeLane (with the n-gram handoff). Bars are pooled over a run's positions, against mlx-lm bf16's numbers at the same positions.

  | run | positions | KL vs bf16's | top-1 (bf16) |
  |---|---|---|---|
  | B = 1, every position decoded | 1486 | ×1.06 | 0.937 (0.937) |
  | B = 8, rows joining at staggered steps | 2972 | ×1.07 | 0.938 (0.937) |
  | prefill to k, then decode k (every k of chat0..2, every 16th of p1024) | 523 | ×0.95 | 0.895 (0.904) |

  A first version decoded only the last 64 positions after a prefill. It failed top-1 by 7 positions out of 320 (chat1 had the most). The split-point run settles it: the prefill path is within noise of decoding from 0 on the same positions (0.895 vs 0.910 over 523), and the two disagree at scattered positions, not right after the handoff.
- [ ] **Long context:** (long4k done: KL ×0.72 of bf16's, top-1 1.000 over its last 64 positions, prefilled in 512-token chunks; 32k still open) long4k (the indexer selects past 2048 tokens), prefilled in 1024-token chunks, then its last 64 positions decoded with forced tokens. **Check:** meets the bars. For 32k there is no fp32 reference (memory), so 32k checks top-1 against mlx-lm's bf16 instead and reports the KL, without a bar.
- [ ] **ANE prefill:** the same prompts with `--prefill ane`. **Check:** meets the bars, and the speed-up from item 6.4 holds with all 40 layers.
- [ ] **Speed and memory:** prefill S = 1024 (GPU-only and ANE), decode B = 1 / 8, and decode at 32k and 128k tokens of context, against mlx-lm. Measure GPU-resident memory with the n-gram tables on the CPU. **Check:** a table in `reports/mlx-lm baseline.md`. Any op below ~70% of its roofline bound gets a note.
- [ ] **Serve:** a multi-turn chat with thinking on, and 8 concurrent requests. **Check:** the `test_server` flows pass with the 35B, and turn 3's TTFT uses the prefix cache.

## Later
- The MTP head (`mtp.hybrid`, 1 full-attention layer).
- The vision tower, its encoder on the ANE through the A2 builder (shared with the 27B's, which the engine also leaves out); needs image input on the GPU first, mlx-vlm as the reference.
- Some routed experts baked on the ANE in fp16: ~6.3 MB each, the hottest 16 per layer ~4 GB and ~0.8 ms of reads per layer (ane-private.md). Waits for item 6's routing histogram, and for the ANE to have idle time: the spike measured ANE ~18-20 ms against GPU ~17 ms per layer.
- The engine on the private framework (A2, stopped): MIL built in C++, no coremltools or Python build step, one builder for the 27B and Qwen4. No speed gain for the 27B with weights as inputs (A1).
- int8 baked ANE weights (~1.8 GB instead of 3.6).
- 3/2-bit experts to fit 24 GB machines.
- Cold experts paged from SSD: needs the routing skew measured first.
