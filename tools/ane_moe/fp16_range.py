"""Does Qwen4-35B-A3B's ANE share fit fp16? Real weights, a real prompt, every layer, against mlx-lm's bf16 forward.

The ANE share (tools/ane_moe/build.py: calls A and B) is emulated on the GPU in fp16, with fp16 weights dequantized
from the 4-bit checkpoint as the ANE would hold them:
  - the 4 hyper-connection streams h stay fp16 from the embedding to the mixer, with both hyper-connections and the
    injects computed on them in fp16;
  - the projections: linear_attn in_proj_* and out_proj, self_attn q/k/v/o and the indexer's index_qk_proj;
  - mlp.gate (the router) and the shared expert with its gate.
Everything else stays as mlx-lm runs it (GPU parts: conv + recurrence, RoPE + attention, routed experts, PLE, the
mixer and lm_head); an fp16 output is rounded to bf16 where a GPU part reads it, which is slightly pessimistic.

Layers are loaded lazily and run one at a time (the n-gram layer reads its ~11 GB of tables once), so the peak
memory is one layer plus the tables. Prints per layer: max |x| over every emulated fp16 tensor, inf/nan count, and
the cosine of the emulated streams vs the reference; then KL and top-1 of the final logits over all positions.

Result 2026-12-06 (1024 tokens: English prose, C++, Chinese): max |x| 2350 (the streams from layer 22 on, matching
bf16's own 2336), 28x under fp16's max, no inf/nan. Against an fp32 forward: bf16 (mlx-lm) mean KL 1.77e-2, top-1
0.953; ANE share in fp16 with the router in fp32 on the GPU 2.01e-2, 0.953; with the router in fp16 too 2.66e-2,
0.954. Per-layer cosine: the fp16 path tracks fp32 a little closer than bf16 until the router is fp16. So the router
stays on the GPU in fp32 (2048 x 256, cheap).

  HF_HOME=/Volumes/T5/huggingface ~/.claude/bin/res run --cpu 2 --mem 16 --name "mllm: qwen4 fp16 range" -- \\
    /Volumes/T5/cache/heavy qwen4-fp16 .venv/bin/python tools/ane_moe/fp16_range.py [MODEL] [TOKENS]
"""
import math
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models import qwen4_exp
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

F16, BF16 = mx.float16, mx.bfloat16
FP16_MAX = 65504.0
ANE_LINEARS = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a",
               "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "self_attn.indexer.index_qk_proj", "mlp.gate", "mlp.shared_expert.gate_proj",
               "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "mlp.shared_expert_gate")


class Stats:
    def __init__(self):
        self.max, self.bad, self.where = 0.0, 0, ""

    def see(self, name, x):
        m = mx.max(mx.abs(x.astype(mx.float32))).item()
        if not math.isfinite(m):
            self.bad += 1
        elif m > self.max:
            self.max, self.where = m, name
        return x


def fp16_weight(m):
    if isinstance(m, nn.QuantizedLinear):
        return mx.dequantize(m.weight, m.scales, m.biases, group_size=m.group_size, bits=m.bits).astype(F16)
    return m.weight.astype(F16)


class Fp16Linear(nn.Module):
    """An ANE linear: fp16 in, fp16 weight, fp16 out; the GPU reads the result as bf16."""

    def __init__(self, m, name, stats):
        super().__init__()
        self.w, self.name, self.stats = fp16_weight(m), name, stats
        self.freeze()

    def __call__(self, x):
        y = self.stats.see(self.name, x.astype(F16) @ self.w.T)
        return y.astype(BF16)


def fp16_hyper(mod, h, stats, tag):
    """GatedResidual in fp16 on fp16 streams."""
    hc, d = mod.hc, mod.d
    normed = mx.fast.rms_norm(h.reshape(*h.shape[:-1], hc, d), None, eps=mod.hc_norm.eps)
    normed = stats.see(tag + ".normed", (normed * mod.hc_norm.weight.astype(F16).reshape(hc, d)).astype(F16))
    down = stats.see(tag + ".down", normed.reshape(h.shape) @ fp16_weight(mod.input_mix_weight_down).T)
    w = nn.silu(down[..., :mod.lowrank] / hc)
    w = mx.sigmoid(stats.see(tag + ".up", w @ fp16_weight(mod.input_mix_weight_up).T))
    mixed = stats.see(tag + ".mixed", (w.reshape(*w.shape[:-1], hc, d) * normed).mean(axis=-2))
    inject = 2 * mx.sigmoid(down[..., mod.lowrank:] / hc) if mod.use_combine else None
    return mixed, inject


def fp16_inject(h, x, inject, stats, tag):
    add = (x.astype(F16)[..., None, :] * inject[..., None]).reshape(h.shape)
    return stats.see(tag, h + add)


def swap_linears(layer, stats, i, paths=ANE_LINEARS):
    for path in paths:
        parent_path, _, leaf = path.rpartition(".")
        parent = layer
        try:
            for p in parent_path.split("."):
                parent = getattr(parent, p)
            m = getattr(parent, leaf)
        except AttributeError:
            continue
        setattr(parent, leaf, Fp16Linear(m, f"L{i}.{path}", stats))


def emulated_layer(layer, h, ids, mask, conv_mask, stats, i):
    if layer.ple is not None:
        ple = layer.ple(h.astype(BF16), ids, None, mask=conv_mask)
        h = stats.see(f"L{i}.h+ple", h + ple.astype(F16))
    x, inject = fp16_hyper(layer.attn_hyper_connection, h, stats, f"L{i}.attn_hc")
    if layer.layer_type == "linear_attention":
        x = layer.linear_attn(x.astype(BF16), conv_mask, None)
    else:
        x = layer.self_attn(x.astype(BF16), mask, None)
    h = fp16_inject(h, x, inject, stats, f"L{i}.h(attn)")
    x, inject = fp16_hyper(layer.mlp_hyper_connection, h, stats, f"L{i}.mlp_hc")
    return fp16_inject(h, layer.mlp(x.astype(BF16)), inject, stats, f"L{i}.h(mlp)")


def prompt_ids(path, n):
    """A third each of English prose, C++ code and Chinese."""
    tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    repo = Path(__file__).resolve().parents[2]
    chinese = "".join(f"第 {k} 段：用中文解释一下 KV cache 的分页设计，以及为什么前缀缓存能减少首字延迟。\n" for k in range(200))
    parts = [(repo / "docs/architecture.md").read_text(), (repo / "src/engine.mm").read_text(), chinese]
    ids = [i for text in parts for i in tok.encode(text).ids[:n // 3 + 1]]
    return mx.array(ids[:n])[None]


def cosine(a, b):
    a, b = a.astype(mx.float32).flatten(), b.astype(mx.float32).flatten()
    return (mx.sum(a * b) / mx.sqrt(mx.sum(a * a) * mx.sum(b * b))).item()


def main():
    """Four forwards side by side, layer by layer: fp32 (the yardstick), bf16 (mlx-lm as it runs), the ANE emulation
    with the router in fp32 on the GPU, and the ANE emulation with the router in fp16 on the ANE."""
    model_id = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Qwen4-35B-A3B-4bit"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(model_id, local_files_only=True))
    model, _ = load_model(path, lazy=True, strict=False,
                          get_model_classes=lambda config: (qwen4_exp.Model, qwen4_exp.ModelArgs))
    inner = model.model
    ids = prompt_ids(path, n)
    emb = mx.tile(inner.embed_tokens(ids), (1, 1, inner.hc))
    mask = create_attention_mask(emb, cache=None)
    conv_mask = create_ssm_mask(emb, cache=None)
    h = {"fp32": emb.astype(mx.float32), "bf16": emb, "ane, router gpu": emb.astype(F16), "ane": emb.astype(F16)}
    mx.eval(h)
    total = Stats()
    print(f"{ids.shape[1]} tokens; per layer: cos vs fp32 of bf16 / ane router gpu / ane; ane max |x| (where), inf/nan")
    for i in range(len(inner.layers)):
        layer = inner.layers[i]
        for k in ("fp32", "bf16"):
            h[k] = layer(h[k], mask=mask, conv_mask=conv_mask, cache=None, ids=ids)
            mx.eval(h[k])
        stats = Stats()
        swap_linears(layer, stats, i, [p for p in ANE_LINEARS if p != "mlp.gate"])
        h["ane, router gpu"] = emulated_layer(layer, h["ane, router gpu"], ids, mask, conv_mask, stats, i)
        mx.eval(h["ane, router gpu"])
        swap_linears(layer, stats, i, ["mlp.gate"])
        h["ane"] = emulated_layer(layer, h["ane"], ids, mask, conv_mask, stats, i)
        mx.eval(h["ane"])
        cos = " / ".join(f"{cosine(h[k], h['fp32']):.6f}" for k in ("bf16", "ane, router gpu", "ane"))
        print(f"L{i:2} {layer.layer_type[:6]}{' +ple' if layer.ple is not None else '     '} cos {cos}"
              f"  max {stats.max:7.1f} ({stats.where}) bad {stats.bad}", flush=True)
        if stats.max > total.max:
            total.max, total.where = stats.max, stats.where
        total.bad += stats.bad
        inner.layers[i] = None  # free the layer's weights (the n-gram tables with layer 1)
        del layer
        mx.clear_cache()
    print(f"overall max |x| {total.max:.1f} ({total.where}), fp16 max {FP16_MAX:.0f}, headroom "
          f"{FP16_MAX / max(total.max, 1e-9):.1f}x; inf/nan {total.bad}")
    logits = {k: model.lm_head(inner.hyper_connection_mixer(v.astype(mx.float32 if k == "fp32" else BF16)))
              .astype(mx.float32) for k, v in h.items()}
    lp = {k: nn.log_softmax(v, axis=-1) for k, v in logits.items()}
    for k in ("bf16", "ane, router gpu", "ane"):
        kl = mx.sum(mx.exp(lp["fp32"]) * (lp["fp32"] - lp[k]), axis=-1)
        top1 = mx.mean(mx.argmax(logits["fp32"], -1) == mx.argmax(logits[k], -1)).item()
        print(f"{k:16} vs fp32: mean KL {mx.mean(kl).item():.2e}, max KL {mx.max(kl).item():.2e}, top-1 {top1:.4f}")

if __name__ == "__main__":
    main()
