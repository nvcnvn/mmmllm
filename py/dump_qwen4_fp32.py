"""Qwen4 whole-model accuracy bars (docs/target-qwen4.md item 0.4): an fp32 forward and mlx-lm's own bf16 forward of
the real 4-bit checkpoint, teacher-forced, logits at every position.

  HF_HOME=/Volumes/T5/huggingface ~/.claude/bin/res run --cpu 2 --mem 16 --name "mllm: qwen4 fp32 bars" -- \\
    /Volumes/T5/cache/heavy qwen4-fp32 .venv/bin/python py/dump_qwen4_fp32.py [MODEL] [OUT]

Teacher forcing, not greedy: greedy runs of two implementations stop being comparable at their first different
token, and the whole 30 GB model never has to be resident. The 40 layers are streamed one at a time (as
tools/ane_moe/fp16_range.py does), each sequence a single prefill with no cache.

Sequences: chat0..2 (py/test_engine.py PROMPTS with the checkpoint's chat template, then a written answer, all
of it), p1024 (fp16_range.py's 1024-token prompt) and long4k (4096 tokens of the same mix, past indexer_budget 2048).

OUT defaults to $MLLM_CACHE/golden/qwen4-modules/. fp32_ref.safetensors, per sequence NAME:
  NAME/tokens [T] int32; NAME/ids [T, 64] int32 and NAME/logits [T, 64] f32: the fp32 forward's top-64 (descending);
  NAME/lse [T] f32: logsumexp of its full logits; NAME/bf16_kl [T] f32: KL(fp32 || bf16) over the full vocabulary;
  NAME/bf16_kl64 [T] f32: the same over the fp32 top-64 plus one bucket for the rest (what the C++ tests compute from
  ids/logits/lse, as tests/test_batch.mm does); NAME/bf16_top1 [T] uint8: bf16's argmax equals fp32's.
Prints the bars per sequence: mean KL (full and top-64), max KL, top-1.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models import qwen4_exp
from mlx_lm.utils import load_model
from transformers import AutoTokenizer

from dump_qwen4_ref import prompt_tokens
from test_engine import PROMPTS

F32, BF16 = mx.float32, mx.bfloat16
TOP, CHUNK = 64, 512
ANSWERS = [
    "The sky looks blue because sunlight is made of many colors, and the tiny bits of air bounce blue light around "
    "much more than red light. So when you look up, blue light comes at you from every part of the sky. Three other "
    "things it explains: sunsets look red and orange because the light travels through more air and the blue gets "
    "scattered away; faraway mountains look a little blue; and smoke from a candle can look bluish against a dark "
    "background. It is the same trick each time: small things in the air scatter short, blue light the most.",
    "Shared pool of light,\nCPU and GPU drink\nfrom one quiet well.\n\nNo copies cross the bridge,\nbytes rest where "
    "they were born,\nevery core at home. Memory without walls lets the model breathe; the weights stay put while "
    "the work moves to them, and the fan stays quiet through the long night of tokens.",
    "391. To check: 17 times 20 is 340, and 17 times 3 is 51, so 340 plus 51 gives 391. Another way: 23 times 17 "
    "is 23 times 10, which is 230, plus 23 times 7, which is 161, and 230 plus 161 is again 391. Both ways agree, so "
    "the answer is 391. If you want to double check without multiplying, 391 divided by 17 is exactly 23.",
]


def sequences(path):
    tok = AutoTokenizer.from_pretrained(str(path))
    seqs = {}
    for n, (messages, answer) in enumerate(zip(PROMPTS, ANSWERS)):
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False)
        ids = list(ids) + tok.encode(answer, add_special_tokens=False)
        seqs[f"chat{n}"] = ids
    seqs["p1024"] = prompt_tokens(path, 1024)
    seqs["long4k"] = prompt_tokens(path, 4096)
    return seqs


def logits_in_chunks(model, h, dtype):
    """mixer + lm_head over CHUNK positions at a time: [T, vocab] f32 never exists at once for long sequences."""
    for s in range(0, h.shape[1], CHUNK):
        x = h[:, s:s + CHUNK].astype(dtype)
        yield model.lm_head(model.model.hyper_connection_mixer(x)).astype(F32)[0]


def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Qwen4-35B-A3B-4bit"
    cache_root = os.environ.get("MLLM_CACHE") or "/Volumes/T5/cache/mllm"
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else f"{cache_root}/golden/qwen4-modules")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = Path(snapshot_download(model_id, local_files_only=True))
    model, _ = load_model(path, lazy=True, strict=False,
                          get_model_classes=lambda config: (qwen4_exp.Model, qwen4_exp.ModelArgs))
    inner = model.model
    seqs = sequences(path)
    ids = {k: mx.array(v)[None] for k, v in seqs.items()}
    h = {}
    for k, x in ids.items():
        e = mx.tile(inner.embed_tokens(x), (1, 1, inner.hc))
        h[(k, F32)], h[(k, BF16)] = e.astype(F32), e
    masks = {k: create_attention_mask(h[(k, BF16)], cache=None) for k in seqs}
    mx.eval(h)
    for i in range(len(inner.layers)):
        layer = inner.layers[i]
        for (k, dtype) in h:
            h[(k, dtype)] = layer(h[(k, dtype)], mask=masks[k], conv_mask=None, cache=None, ids=ids[k])
            mx.eval(h[(k, dtype)])
        inner.layers[i] = None  # free the layer's weights (the n-gram tables with layer 1)
        del layer
        mx.clear_cache()
        print(f"layer {i} done", flush=True)
    out, bars = {}, {}
    for k in seqs:
        parts = {n: [] for n in ("ids", "logits", "lse", "kl", "kl64", "top1")}
        for ref, got in zip(logits_in_chunks(model, h[(k, F32)], F32), logits_in_chunks(model, h[(k, BF16)], BF16)):
            lp_ref, lp_got = nn.log_softmax(ref, axis=-1), nn.log_softmax(got, axis=-1)
            top = mx.argsort(-ref, axis=-1)[:, :TOP]
            parts["ids"].append(top.astype(mx.int32))
            parts["logits"].append(mx.take_along_axis(ref, top, axis=-1))
            parts["lse"].append(mx.logsumexp(ref, axis=-1))
            parts["kl"].append(mx.sum(mx.exp(lp_ref) * (lp_ref - lp_got), axis=-1))
            # top-64 + one bucket for the rest, from the reference's top-64 only (tests/test_batch.mm)
            p_ref, p_got = mx.exp(mx.take_along_axis(lp_ref, top, -1)), mx.exp(mx.take_along_axis(lp_got, top, -1))
            rest_ref = mx.maximum(1 - p_ref.sum(-1), 1e-30)
            rest_got = mx.maximum(1 - p_got.sum(-1), 1e-30)
            parts["kl64"].append(mx.sum(p_ref * (mx.log(p_ref) - mx.log(p_got)), -1)
                                 + rest_ref * (mx.log(rest_ref) - mx.log(rest_got)))
            parts["top1"].append((mx.argmax(ref, -1) == mx.argmax(got, -1)).astype(mx.uint8))
            mx.eval(parts)
        cat = {n: mx.concatenate(v) for n, v in parts.items()}
        out.update({f"{k}/tokens": ids[k][0].astype(mx.int32), f"{k}/ids": cat["ids"], f"{k}/logits": cat["logits"],
                    f"{k}/lse": cat["lse"], f"{k}/bf16_kl": cat["kl"], f"{k}/bf16_kl64": cat["kl64"],
                    f"{k}/bf16_top1": cat["top1"]})
        bars[k] = {"tokens": len(seqs[k]), "kl": mx.mean(cat["kl"]).item(), "kl64": mx.mean(cat["kl64"]).item(),
                   "kl_max": mx.max(cat["kl"]).item(), "top1": mx.mean(cat["top1"].astype(F32)).item()}
        b = bars[k]
        print(f"{k:7} {b['tokens']:5} tokens: bf16 vs fp32 mean KL {b['kl']:.2e} (top-64 {b['kl64']:.2e}), "
              f"max {b['kl_max']:.2e}, top-1 {b['top1']:.4f}", flush=True)
    mx.save_safetensors(str(out_dir / "fp32_ref.safetensors"), out)
    (out_dir / "fp32_bars.json").write_text(json.dumps(bars, indent=1))


if __name__ == "__main__":
    main()
