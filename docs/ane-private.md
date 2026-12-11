# The ANE through its private framework

What the ANE can do on this M4 Pro when driven directly (`AppleNeuralEngine.framework`: `_ANEInMemoryModel`,
`_ANERequest`, IOSurface I/O; no Core ML), measured 2026-12-11 with `tools/ane_private_bw.m` (usage in its header).
The API follows github.com/maderix/ANE (cloned in `/Volumes/T5/Codes/maderix-ANE`, a reference only). Every timing below passed a CPU
check of the ANE's output (rel err ≤ 1e-2); all under the heavy lock.

## Results

Test graph: a chain of L baked 1×1 convs (C × C) with ReLU between, input [1, C, 1, S] fp16. Median of 21 evals.

| | Result |
|---|---|
| Weight read, fp16 | **~124 GB/s** (62 G weights/s) from 134 MB per call up; 3.2× the 39 GB/s measured through Core ML (`tools/ane_bench.py`) |
| Weight read, int8 (per-row scale) | same time per *byte* as fp16: ~124 G weights/s |
| Weight read, uint4 (per-row scale + zero point) | same time per *weight* as int8: ~132 G weights/s (66 GB/s of 4-bit). Below 8 bits buys memory, not speed |
| Old 39 GB/s | the 4096 × 4096 unsplit shape, not Core ML: the same graph here gives 39.1. 1024- and 2048-wide read at 117-125 |
| Several models in flight (2, 4) | 123-127 GB/s in total: one ceiling, no gain |
| Per-call cost | ~0.1 ms (fit of time vs bytes at S = 1) |
| Compute | **17.8 TFLOPS** fp16 at C = 1024, S = 256 (Core ML's best here was 14.4, on other graphs: not yet the same graph) |
| Compute-bound from | fp16 S ≈ 140 tokens per weight read; int8 / uint4 S ≈ 70 |

Sweep at C = 1024 (GB/s of weights, fp16 / int8):

| L (fp16 MB) | S = 1 | S = 32 | S = 64 | S = 256 |
|---|---|---|---|---|
| 2 (4) | 31 / 17 | 39 / 20 | 34 / 20 | 24 / 13 |
| 8 (17) | 63 / 53 | 73 / 55 | 84 / 53 | 48 / 12 |
| 32 (67) | 110 / 95 | 109 / 94 | 109 / 92 | 65 / 32 |
| 128 (268) | 125 / 119 | 124 / 118 | 125 / 120 | 69 / 33 (17.8 / 16.9 TFLOPS) |

## What the compiler accepts (ANECCompile, coremltools-made MIL fed to the private compiler)

| Weight form | ANE |
|---|---|
| fp16 const, LUT4 (`constexpr_lut_to_dense`, 16 rows per LUT), int8 / int4 / uint4 per output row (`constexpr_blockwise_shift_scale`, no offset or integer offset) | compiles |
| Any per-block scale inside a row (MLX's 64-input groups), any fp16 offset | **fails** (int8, int4, uint4 alike) |

So MLX 4-bit weights can't be used as they are: they need re-quantizing per row (lossy), LUT4 (failed precision
before), or a reformulation (each 64-input block as its own row of a grouped conv, then a sum; MLX's bias as a
separate small matmul on block sums). The reformulation is exact but 6.5-7× slower than fp16 (below, "Exact MLX
4-bit, baked").

## Multi-input requests work

maderix/ANE reports error 0x1D for a request with more than one input and packs every input into one surface. That
error is the surface sizing (Gotchas, second item), not the input count: `tools/ane_block.m multi` evaluates a graph
with 3 IOSurface inputs (two [1, 256, 1, 64] activations and a 2-D [384, 256] weight) and 3 outputs through one
`_ANERequest`, twice with fresh inputs, and matches the CPU (rel err ≤ 6.6e-4 over 3 runs, cos 1.000000). No packing needed.
- The load reply lists inputs and outputs **sorted by name** (`a b w` for a function declared `(b, a, w)`;
  outputs as `<name>@output`), and the request's indices follow that list: bind surfaces by `Name`, not by position.
- A 2-D [H, W] tensor is one plane (Channels 1, Height H, RowStride = W × 2 rounded up to 64); a [1, C, 1, S] one is
  C planes of `PlaneStride` bytes. Element (c, h, w) sits at c·PlaneStride + h·RowStride + 2w.

## The 27B block (target-qwen4.md §A1)

`tools/ane_block.m block S input|fp16 LAYER...` builds the dense block of `py/mmmllm/ane.py` (`_build`'s graph:
o_proj + residual, RMSNorm as layer_norm over [x, -x], FFN, norm, the layer's projections; Cin ≤ 1024 × Cout ≤ 4096
pieces) as MIL text in C, from the real Qwen3.6-27B weights in the engine's weights cache, with activations in the
ANE's [1, C, 1, S] layout. Layers 0 / 1 / 3 / 4 are the kinds none_linear / linear_linear / linear_full /
full_linear. Inputs: the same deterministic random x and o in every run; weights dequantized from MLX 4-bit to fp16
as the GPU does. `-c` runs Core ML's block (from `ane.py build`) on the same inputs and compares every output.

| Block, S | weights as inputs (private) | Core ML, these ane.py blocks |
|---|---|---|
| none_linear, 512 / 1024 | 10.8 / 18.9 ms | |
| linear_linear, 512 / 1024 | 46.8 / 83.3 ms (8.4 / 9.4 TFLOPS) | |
| linear_full, 512 / 1024 | 47.5 / 84.4 ms | 82.1-82.4 ms at S 1024 |
| full_linear, 512 / 1024 | 47.0 / 83.3 ms | |
| compile (first, in-memory) | 0.9-1.4 s none_linear, 5.5-7.7 s the others | |

- Every output of all 8 blocks is **bit-identical** to Core ML's (rel err 0, cos 1.000000), although Core ML's graph
  is [S, C] matmuls with `transpose_y` and this one is [1, C, 1, S] with W·X: the compiler lowers both the same.
- The Core ML number is the review's: the same `ane.py` block, timed in the same process the way `src/ane.mm` runs it
  (IOSurface-backed inputs and output backings), 82.1-82.4 ms at S 1024; the review re-ran this route at 83.4 / 84.5
  ms. (The 47.4 / 82.5 ms quoted in target-qwen4.md is older: 2026-11-25, `tools/ane_layer.py`, random weights.)
- Same speed as Core ML (within ~2%): with weights as inputs the block is the graph's own limit (~9.4 TFLOPS of 17.8), not Core
  ML's overhead. The private framework alone buys nothing here.

### Baked fp16 weights (the ceiling for this graph)

`block S fp16`: the same graph with each Cin ≤ 1024 × Cout ≤ 4096 piece a baked fp16 const (dequantized from the
4-bit weights as the GPU does, 745-767 MB a layer) and a 1×1 conv in place of the matmul; gammas baked too. Inputs
are only x and o.

| Block | S 512 | S 1024 | vs weights as inputs |
|---|---|---|---|
| none_linear | 6.5 ms | 12.3 ms | 1.5-1.7× |
| linear_linear | 27.3 ms | 55.1 ms (14.2 TFLOPS) | 1.7× / 1.5× |
| linear_full | 27.9 ms | 56.2 ms | 1.7× / 1.5× |
| full_linear | 27.3 ms | 54.2 ms (14.5 TFLOPS) | 1.7× / 1.5× |
| compile | 0.8 s / 3.7-4.2 s (none_linear / others) | same | + 0.3-1.4 s to build the blob on one CPU core |

- Outputs again bit-identical to Core ML's block fed the same fp16 weights as inputs (rel err 0, cos 1).
- **Memory** (`hold 1024 fp16 1 2 5`: three layers loaded at once): the process keeps no copy once the model is
  handed the weight file mapped (footprint +0.07 GB a layer: its I/O surfaces); aned's RSS doesn't move (0.04 GB;
  `footprint` / `vmmap` of aned need root). System wired memory rose 1.42 GB for the three (0.47 a layer, ~0.77
  expected) and fell 0.74 at unload: three other sessions make it noisy. The compiler needs the weight file on disk
  (`verifyBundleAtPath: invalid model` without it), and for a cold compile only under `NSTemporaryDirectory()` (on the
  internal disk; `TMPDIR` is ignored, and a directory on the T5 drive fails the same way): 0.77 GB a layer, written
  for the compile and load and deleted right after (the model keeps the file mapped).
- 64 layers of fp16 would be ~48 GB: a ceiling to compare with, not a route.

### Exact MLX 4-bit, baked (deleted from the tool after the decision; the code is in commit 2d0eb15)

`block S q4` (at 2d0eb15): each Cin ≤ 1024 piece becomes a grouped conv (groups = 16) whose row b·np + r is 64-input block b of
weight row r: the uint4 data byte-copied from the weights cache, MLX's scale of that block as the row's fp16 scale,
no offset (the form the compiler takes). The 16 blocks' outputs are summed (slice + add), and MLX's bias is a
second small conv, [Cout, Cin / 64] fp16, over x's 64-input block sums (a ones grouped conv). Nothing re-quantized.

| | S 512 | S 1024 |
|---|---|---|
| none_linear | 42.2 ms | 84.3 ms |
| linear_linear / linear_full / full_linear | 184-190 ms | 370-387 ms (~2.07 TFLOPS) |
| vs fp16 baked | **6.5-7× slower** | same |
| compile | 1.5 s / 5.6-6.2 s, blob built in 15-60 ms (a byte copy) | |

- **Exact:** `ane_block q4check 0 1 3 4` (CPU, at 2d0eb15) rebuilds every weight the four blocks compute with, fp16 scale × q +
  fp16 bias, from the emitted blob layout and compares it with MLX's bf16 scale × q + bf16 bias (unrounded, as MLX's
  quantized matmul uses it): 0 of 1.22 G differ. Over all 64 layers, 535 of 751.6 M scales are below fp16's normal
  range (|s| ≤ 7.6e-6) and lose bits as subnormals (error ≤ 3e-8 per scale); every bias and every other scale
  converts exactly.
- Output vs the fp16-baked block: cos ≥ 0.999990, rel err 2.2e-3 to 6.1e-3 (the fp16-baked weights are rounded,
  these aren't).
- Memory: `hold 1024 q4` (2d0eb15) with 8 layers: +0.42 GB a layer of IOKit pageable memory (3.19 → 6.52 GB, back to 3.16 at
  unload), twice the 0.216 GB blob; the same reading for fp16 is +0.19 GB IOKit + ~0.5 GB wired a layer. Not the
  0.23 GB hoped for.
- Why slow: the per-block scale forces each 64-input partial sum out of the conv: a [16 × 4096, S] intermediate per
  piece, 16× the output, written and read back. Summing it with `reshape` to [1, 16, np, S] + `reduce_sum` was 3.8×
  slower still (162 ms for none_linear at S 512).
- A LUT per (row, 64-input block) holding the 16 values s·q + b (fp16-rounded, 1 byte a weight) would run at baked
  speed, but the compiler rejects LUT blocks along the input axis (`InvalidMILProgram`); the same op with a LUT per
  16 rows compiles and runs at 6.9 ms (fp16-baked speed). So no exact or fp16-exact 4-bit form runs fast.

### Compile and load

| Route | programs | first start (cold compile) | later starts (aned cache) |
|---|---|---|---|
| weights as inputs | 8 (4 kinds × S 512 / 1024) | 0.9-1.4 s none_linear, 5.5-7.7 s each other kind: ~45 s once | 5-20 ms load each |
| baked fp16 | 64 layers × 2 | 1.4 s blob (dequant, 1 core) + 3.8 s compile + 1.3 s hash / write / load: ~6.5 s a layer, ~7 min a chunk size | 1.4 + 1.3 s a layer: ~3 min (and ~48 GB) |
| exact 4-bit | 64 layers × 2 | 0.06 s blob + 5.6-6.2 s compile: ~6.4 min a chunk size | 0.06 + 0.35 s a layer: ~26 s |

- **aned caches compiled programs across processes**, keyed by the model's identifier (a hash of MIL text + weights):
  `compiledModelExists` is true in a second process and `loadWithQoS` alone takes 5-20 ms. But `compileWithQoS`
  doesn't consult that cache (7.7 s every call): check `compiledModelExists` first. `purgeCompiledModel` drops the
  entry. Value names must not depend on what was built before in the process, or the text and the hash change
  (`tools/ane_block.m` restarts its numbering per program). The cache is root-owned: its place and size aren't
  readable; free space on the data volume fell 207 MB for one cold exact-4-bit layer (fp16: no visible change).
- **The limit is on loaded programs, not compiles** (`ane_block limit N keep|free`): 122 distinct programs stay
  loaded in one process, the 123rd fails with `Program load failed — no ANE resources` (code 54); compiled and
  unloaded one at a time, 140 of 140 pass. Weights as inputs needs 8. A baked route at 64 layers × 2 chunk sizes needs
  128: **one program per layer with two functions** (S 512 and S 1024) works (`ane_block procedures`: each function
  is a procedure, run by `procedureIndex`, PASS), so 64: the review loaded 130 two-procedure programs and 122 stayed
  loaded, so two procedures count as one program. Padding the 512 tail to 1024 would be the other way out.
  Each procedure has its own `NetworkStatusList` entry, and the request's input / output indices are the symbol
  indices `ANEFModelProcedures[p]` lists (procedure 1's x is symbol 1), else eval fails. Whether two procedures
  share their baked weights in memory is not measured.

## Decision (2026-12-11): the engine stays on Core ML

| Route | 27B block, S 1024 | ANE memory, 64 layers | first start / later | Verdict |
|---|---|---|---|---|
| **Core ML, weights as inputs (today)** | 82.5 ms; ~191 tok/s ANE-only prefill (64 × ~83 ms a 1024 chunk) | none of its own (the GPU dequantizes into surfaces each layer) | coremltools + Python build | **kept** |
| Weights as inputs, private framework | 83.3-84.4 ms (~9.4 TFLOPS), bit-identical to Core ML | none of its own | ~45 s compile once, then 5-20 ms a program | no speed over Core ML: not worth moving the engine |
| Baked fp16 | 54-56 ms (~14.3 TFLOPS); ~290 tok/s if it fit | ~0.7 GB a layer, **~48 GB** | ~7 min / ~3 min | doesn't fit beside the GPU's 15 GB of 4-bit weights and the KV cache on 64 GB |
| Baked exact MLX 4-bit | 370-387 ms (~2 TFLOPS) | ~0.42 GB a layer, ~27 GB | ~6.4 min / ~26 s | 4.5× slower than weights as inputs: lost, tool code deleted |

- On this Mac the private framework gives the 27B no speed over Core ML with weights as inputs (the same graph, the
  same lowering, bit-identical outputs), so **the engine stays on Core ML** (user, 2026-12-11; A2 stopped, its plan
  in target-qwen4.md Later). Moving would only have removed coremltools and the Python build step.
- The private framework's **baked fp16 blocks** (`tools/ane_block.m block S fp16`: runtime `ane_load` / `ane_eval`,
  surfaces bound by name, the MIL emitter, `compiledModelExists` before `compileWithQoS`) stay as group 6's fallback
  for Qwen4's calls, where baked weights fit.
- Not chosen but open: baking only some layers in fp16 saves ~29 ms a layer per 1024 chunk for 0.75 GB each (8 GB:
  ~10 layers, ~6% faster prefill): poor value against KV-cache memory. A lossy per-row int8 or LUT4 bake was not
  measured (precision failed before for LUT4).
- Noted, not built: the GPU taking a share of the block's matmuls while the ANE runs the rest (~285 tok/s
  *estimate* for a lone 4096 prompt).

## Gotchas
- Blob chunk headers need the size and absolute data offset (MILBlob v2: u32 0xDEADBEEF, u32 dtype 1 fp16 / 4 int8 /
  8 int4 / 11 uint4, u64 bytes, u64 offset). maderix/ANE's blobs leave them out and the compiler then reads the
  header bytes as weights: its benchmarks time wrong numbers.
- I/O surfaces: each channel's plane is padded to 64 bytes; take `BatchStride` / `PlaneStride` from
  `modelAttributes[NetworkStatusList][0][LiveInputList]` or eval fails with 0x1D.
- iOS18 constexpr ops take their tensors inline (`data = tensor<uint4, ...>(BLOBFILE(...))`), as coremlcompiler writes them.
- Test weights must be zero-mean, or a ReLU chain overflows fp16 (the ANE then outputs 0).

## What it changes
- **27B prefill**: its block with weights as inputs is ~9.4 TFLOPS through either runtime; baked fp16 reaches ~14.3
  but can't fit. The engine stays on Core ML (Decision above).
- **Qwen4 (group 6):** calls A and B are built by `py/mmmllm/ane.py` (Core ML), with `tools/ane_block.m`'s baked fp16
  blocks as the fallback; exact 4-bit runs 6.5-7× slower than fp16 on the ANE, so it replaces neither.
- **Decode** stays on the GPU: ~124 GB/s at most, half the GPU's, and a 27B int8 step would take ~0.22 s.
