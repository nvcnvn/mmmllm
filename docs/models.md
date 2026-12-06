# Models as programs

`src/program.mm` is the only code that knows which model runs. `program_of(spec)` writes the model as a list of steps, one
`Op` each, per layer. The lanes walk that list:

- The GPU lanes encode every step with `encode()`.
- The ANE lane gives each run of weight steps to one Core ML block and the arena steps to the GPU.

`GpuOps` has one public op per `Op` and never asks which model it runs. Adding a model means:

1. Writing its program function, which reads like the model card's layer diagram.
2. Adding a `GpuOps` op, with its kernel test, for every step kind it doesn't have yet.

## Step kinds

Steps fall into three groups, decided by what they touch. The group says where the step can run.

| Group | Touches | Runs on | Today's steps |
|---|---|---|---|
| weights | Weights and the row's activations only | GPU, or ANE in prefill | `full_attention_inputs`, `linear_attention_inputs`, `attention_output`, `dense_mlp`, `final_norm` |
| arena | K/V pages or recurrent state | GPU | `full_attention`, `sparse_attention`, `gated_delta` |
| table | A table lookup | GPU (`embed`); CPU for the n-gram tables | `embed` |

A **segment** runs from just after one arena step to the next arena step, inclusive. Segment `i` is Python's `dense(i)`
followed by `attn(i)`, which is what the golden trace records. Prefill chains its command buffers by segment, and the ANE
lane takes one segment's weight steps per Core ML call.

## Qwen3.5 / 3.6 (now)

```
embed
per layer:  [full|linear]_attention_inputs   (weights)
            full_attention | gated_delta      (arena)   ← full every 4th layer
            attention_output, dense_mlp       (weights)
final_norm
```

## Qwen4 (next, docs/target-qwen4.md)

Qwen4 has these new step kinds:

- `hyper_mix_in` and `hyper_inject`: the 4-stream hyper-connections around each sub-block;
- `route`: the router, in fp32, plus top-8;
- `experts`: gathered 4-bit SwiGLU over the routed experts, weighted;
- `shared_expert`;
- `sparse_attention`: QSA, the indexer then attention over its top blocks (`index_qk` is projected in `full_attention_inputs`);
- `ngram`: the CPU table lookup, then the short conv;
- `mixer_out`: the final stream mix.

```
embed_streams                                                    (the embedding in all 4 streams)
per layer:  layer 1 only: ple                                    (arena: n-gram rows from the CPU, conv in the state slot)
            attention_hyper_mix, full/linear inputs              (weights)  ┐ ANE call B
            sparse_attention | gated_delta                       (arena)
            output_projection, attention_inject                  (weights)  ┐
            mlp_hyper_mix                                        (weights)  ┘ ANE call A (+ shared expert)
            route, experts                                       (GPU: fp32 router, gathered experts + shared)
            mlp_inject                                           (weights)  → next layer's call B
mix_final_streams                                                (no final norm: the mixer norms)
```

This shows why the ANE lane groups runs of weight steps and doesn't take one block per segment. A Qwen4 segment has two
weight runs, split by the GPU's `route` and `experts`.

## The models around (configs read 2026-12-06)

Each subsystem below is a step kind, or a variant of one, that a new model would add:

| Subsystem | Models | Step it becomes | Notes |
|---|---|---|---|
| GQA full attention, output gate, q/k norm | Qwen3.5/4, MiniMax M3.1, MiMo V2.6 | `full_attention` | have |
| Sliding-window attention (128), attention sinks | gpt-oss, MiMo V2.6, DeepSeek V4 | `sliding_attention` (arena) | Pages older than the window can be freed: an allocator change, not a model change |
| Gated DeltaNet | Qwen3.5/4, Qwen3.8 | `gated_delta` | have |
| KDA (Kimi Delta Attention) | Kimi Linear 48B, GLM-5.3 | `kda` (arena) | Same state shape as Gated DeltaNet; the decay is per channel, not per head |
| MLA (latent K/V, `kv_lora_rank` 512) | Kimi K3, Kimi Linear, GLM-5.3 | `mla_inputs` (weights) + `mla_attention` (arena) | A page holds the 512-wide latent and the RoPE part, not K/V heads |
| Compressed K/V (`compress_ratios` per layer) | DeepSeek V4 / V4.1 | `compress` (arena) + `full_attention` over compressed pages | Every few tokens a block of K/V is pooled into one; a page kind per ratio |
| Sparse selection by a learned indexer | Qwen4 QSA, DeepSeek DSA, GLM-5.3, MiniMax block-sparse | `indexer` (arena), then attention over the selected positions | One kernel family that varies by budget, block size and pooling. Qwen4's comes first |
| Cross-layer sharing (K/V, indexer, candidates) | DeepSeek V4.1 (`kv_source_layer_ids`, `index_source_layer_ids`) | The step reads another layer's pages | Memory: a page holds only the source layers |
| Hyper-connections (`hc` 4 streams) | Qwen4 (static + low-rank), DeepSeek V4, GLM-5.3 (Sinkhorn, 20 iterations) | `hyper_mix_in`, `hyper_inject` | Sinkhorn is a small per-token loop over a 4×4 matrix, a variant of the same step |
| MoE routing | All big ones | `route` | Scoring: softmax (Qwen), sigmoid (GLM, MiniMax, MiMo, Kimi), sqrt-softplus (DeepSeek V4). Bias correction (`noaux_tc`), `routed_scaling_factor`, renormalization. All are router parameters, one step |
| Experts | All big ones | `experts` | Variants: `swiglu_limit` clamp, swiglu-oai (gpt-oss, MiniMax), latent MoE (Kimi K3 runs its experts at 3584 wide, not 7168) |
| Shared experts | Qwen4, DeepSeek, GLM, MiniMax, Kimi | `shared_expert` (weights: fits the ANE) | |
| Dense layers among MoE ones | `first_k_dense_replace`, `moe_layer_freq` | `dense_mlp` | Just the program's per-layer choice |
| Hash routing | DeepSeek V4 (`num_hash_layers` 3) | `route` variant: expert = hash(token) | No router weights |
| Hashed n-gram memory | Qwen4 n-gram (1 layer), DeepSeek V4.1 Engram (layers 1, 14; ~384M rows) | `ngram` (table: CPU) | Same idea: tables memory-mapped, read on the CPU, rows uploaded per token |
| Draft heads | Qwen MTP (have), DeepSeek nextn ×1-3, DeepSeek DSpark | After the program: `apply_mtp` today | DSpark drafts a block of 5 with its own small MoE: another program |
| RoPE variants | YaRN (DeepSeek, gpt-oss), a theta per layer kind (MiMo, DeepSeek compressed) | An argument of the attention step | |

## What fits this Mac (64 GB, 4-bit)

Most of the frontier releases above are 300-550B in total and don't fit. Those that fit carry the same subsystems:

| Model | 4-bit size | Brings |
|---|---|---|
| Qwen4-35B-A3B | 19.7 GB (measured) | hyper-connections, MoE + shared expert, QSA, n-gram |
| Kimi Linear 48B-A3B | ~27 GB | KDA, MLA, sigmoid MoE + shared expert |
| gpt-oss-20b | ~12 GB | sliding window + sinks, MoE with swiglu-oai and a clamp |

After Qwen4, the steps it adds already cover most of DeepSeek V4's: `route` and `experts`, `hyper_*`, `indexer`,
`ngram`. The genuinely new work would be compressed and shared pages, which belong to the memory layout, plus MLA.
