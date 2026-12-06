"""Qwen4 module reference for the C++ unit tests (docs/target-qwen4.md item 0.3): layers 0-3 of the real 4-bit
checkpoint run by mlx-lm's own qwen4_exp modules with fp32 activations (the weights stay 4-bit), every module's
input, output and cache state written out.

  HF_HOME=/Volumes/T5/huggingface ~/.claude/bin/res run --cpu 2 --mem 16 --name "mllm: qwen4 ref" -- \\
    .venv/bin/python py/dump_qwen4_ref.py [MODEL] [OUT]

OUT defaults to $MLLM_CACHE/golden/qwen4-modules/. Reruns are byte-identical. Layers 0-3 are linear, linear + the
n-gram layer (PLE), linear, full attention; reading layer 1 reads its ~11 GB of n-gram tables. The reference is the
venv's mlx-lm (qwen4_exp before upstream's sparse prefill, so the indexer gives a dense key mask).

Files (fp32 activations; ints int32, masks uint8):
  meta.json             {"model", "tokens": {scenario: [[ids of call 0], [ids of call 1], ...]}, "eos"}
  weights.json          {name: {"dtype", "shape", "sha256"?}} every tensor mlx-lm's model reads, as the checkpoint
                        stores it (sanitize changes nothing); sha256 of the raw bytes for layers 0, 1, 3 and the
                        top-level tensors (the n-gram tables excepted: 11 GB)
  A.safetensors         a 600-token prompt as one chunk, then 3 decode steps
  B.safetensors         the same 600 tokens as 2 chunks of 300
  C.safetensors         a 3000-token prompt (past indexer_budget 2048), then 3 decode steps; layer 3 only
  D.safetensors         the n-gram embedding on a 40-token sequence with EOS inside it, from an empty cache
Keys, call N = 0, 1, ... (the prefill chunks, then the decode steps), layer I = 0..3:
  cN/ids                                  [1, S] the call's tokens
  cN/LI/h_in, h_mid, h_out                the 4 streams [1, S, 4*2048]: in, after attention + inject, after MoE + inject
  cN/LI/attn_hc/mixed, inject             the attention hyper-connection ([1, S, 2048], [1, S, 4])
  cN/LI/attn_out                          linear_attn / self_attn output [1, S, 2048]
  cN/LI/mlp_hc/mixed, inject              the MLP hyper-connection
  cN/LI/router_logits [1, S, 256], topk_ids [1, S, 8] (ascending), topk_weights [1, S, 8] (same order)
  cN/LI/shared [1, S, 2048]               sigmoid(shared_expert_gate(x)) * shared_expert(x)
  cN/LI/moe_out [1, S, 2048]              the whole SparseMoeBlock (routed + shared)
  cN/L1/ple_out [1, S, 8192]              the PLE layer's output, added to the streams before the attention hyper-connection
  cN/L1/ngram_rows [1, S, 16]             the hashed row of each n-gram head, ngram_emb [1, S, 2048] their embedding
  cN/L3/attn_in [1, S, 2048], sel_mask [1, 1, S, T] (C only, when the indexer selects; 1 = attended)
  cN/LI/state/conv, rec                   linear layers after the call: conv window [1, 3, 8192], recurrent [1, 32, 128, 128]
  cN/L1/state/ple_conv [1, 9, 8192], ngram_hist [1, 2] (the last 2 tokens, as the cache stores them: token ^ eos)
  cN/L3/state/k, v [1, 2, T, 256]         the attention cache after the call; idx_k, idx_v [1, 1, T, 128] the indexer's
  mixer_out [1, S, 2048], logits_top64 / logits_ids / logsumexp: the mixer and lm_head on c0's L3/h_out (A only)
  D: ids, mults [3], sizes [16], offsets [16] (int64), ngram_rows [1, 40, 16], ngram_emb [1, 40, 2048]
"""
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models import qwen4_exp
from mlx_lm.models.qwen4_exp.layers import _inject
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

F32 = mx.float32
LAYERS = 4
REPO = Path(__file__).resolve().parents[1]


def prompt_tokens(path, n):
    """n tokens: a third each of English prose, C++ code and Chinese."""
    tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    chinese = "".join(f"第 {k} 段：用中文解释一下 KV cache 的分页设计，以及为什么前缀缓存能减少首字延迟。\n" for k in range(400))
    parts = [(REPO / "docs/architecture.md").read_text(), (REPO / "src/engine.mm").read_text(), chinese]
    ids = [i for text in parts for i in tok.encode(text).ids[:n // 3 + 1]]
    assert len(ids) >= n, len(ids)
    return ids[:n]


class Recorder(nn.Module):
    """Wraps the indexer to keep the mask it returns."""

    def __init__(self, inner, out):
        super().__init__()
        self.inner, self.out = inner, out

    def __call__(self, *args):
        r = self.inner(*args)
        if r is not None:
            self.out["sel_mask"] = r
        return r


def ngram_rows(emb, ids, cache):
    """NGramEmbedding.__call__'s rows and embedding, without touching the cache."""
    n, eos = emb.ngram_size, emb.eos_token_id
    prev = cache[3] ^ eos if cache is not None and cache[3] is not None else mx.full((ids.shape[0], n - 1), eos, ids.dtype)
    tokens = emb._ngram_tokens(mx.concatenate([prev, ids], axis=1).astype(mx.int64))
    mixed, rows = tokens[0] * emb._mults[0], []
    for s in range(1, n):
        mixed = mx.bitwise_xor(mixed, tokens[s] * emb._mults[s])
        lo = (s - 1) * emb.heads_per_ngram
        rows.append(mixed[..., None] % emb._sizes[lo:lo + emb.heads_per_ngram])
    rows = mx.concatenate(rows, axis=-1)
    out = mx.concatenate([t(rows[..., h]) for h, t in enumerate(emb.ngram_embedding)], axis=-1)
    return rows.astype(mx.int32), out


def layer_call(layer, i, h, ids, cache, rec, only_attention=False):
    """DecoderLayer.__call__ in fp32 with every intermediate recorded (rec: name -> array)."""
    attn_cache = cache[0] if layer.layer_type == "full_attention" else None
    mask = create_attention_mask(h, cache=attn_cache)
    conv_mask = create_ssm_mask(h, cache=cache if layer.layer_type == "linear_attention" else None)
    if not only_attention:
        rec["h_in"] = h
    if layer.ple is not None:
        rec["ngram_rows"], rec["ngram_emb"] = ngram_rows(layer.ple.ple_embedding, ids, cache)
        rec["ple_out"] = layer.ple(h, ids, cache, mask=conv_mask)
        h = h + rec["ple_out"]
    x, inject = layer.attn_hyper_connection(h)
    if layer.layer_type == "linear_attention":
        out = layer.linear_attn(x, conv_mask, cache)
    else:
        rec["attn_in"] = x
        out = layer.self_attn(x, mask, cache)
    if only_attention:
        rec["attn_out"] = out
        return None
    rec["attn_hc/mixed"], rec["attn_hc/inject"], rec["attn_out"] = x, inject, out
    h = _inject(h, out, inject)
    rec["h_mid"] = h
    x, inject = layer.mlp_hyper_connection(h)
    rec["mlp_hc/mixed"], rec["mlp_hc/inject"] = x, inject
    mlp = layer.mlp
    logits = mlp.gate(x.astype(F32))
    ids_k = mx.sort(mx.argpartition(-logits, mlp.top_k - 1, axis=-1)[..., :mlp.top_k], axis=-1)
    rec["router_logits"], rec["topk_ids"] = logits, ids_k.astype(mx.int32)
    rec["topk_weights"] = mx.softmax(mx.take_along_axis(logits, ids_k, axis=-1), axis=-1)
    rec["shared"] = mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    rec["moe_out"] = mlp(x)
    h = _inject(h, rec["moe_out"], inject)
    rec["h_out"] = h
    return h


def state(layer, cache):
    if layer.layer_type == "full_attention":
        kv, idx = cache[0], cache[1]
        return {"k": kv.keys[..., :kv.offset, :], "v": kv.values[..., :kv.offset, :],
                "idx_k": idx.keys[..., :idx.offset, :], "idx_v": idx.values[..., :idx.offset, :]}
    s = {"conv": cache[0], "rec": cache[1]}
    if layer.ple is not None:
        s.update(ple_conv=cache[2], ngram_hist=cache[3].astype(mx.int32))
    return s


def run(model, chunks, attention_only=False):
    """chunks: token lists, one per call. Returns {key: array}."""
    inner, out = model.model, {}
    caches = model.make_cache()[:LAYERS]
    for n, chunk in enumerate(chunks):
        ids = mx.array(chunk)[None]
        h = mx.tile(inner.embed_tokens(ids), (1, 1, inner.hc)).astype(F32)
        out[f"c{n}/ids"] = ids.astype(mx.int32)
        for i in range(LAYERS):
            layer, rec = inner.layers[i], {}
            if attention_only and layer.layer_type != "full_attention":
                h = layer(h, mask=create_attention_mask(h, cache=None), conv_mask=None, cache=caches[i], ids=ids)
                continue
            if layer.layer_type == "full_attention":
                layer.self_attn.indexer = Recorder(layer.self_attn.indexer, rec)
            h2 = layer_call(layer, i, h, ids, caches[i], rec, only_attention=attention_only)
            if layer.layer_type == "full_attention":
                layer.self_attn.indexer = layer.self_attn.indexer.inner
            if attention_only:
                break
            h = h2
            rec.update({f"state/{k}": v for k, v in state(layer, caches[i]).items()})
            out.update({f"c{n}/L{i}/{k}": v for k, v in rec.items()})
            mx.eval(out)
        if attention_only:
            rec.update({f"state/{k}": v for k, v in state(layer, caches[3]).items()})
            out.update({f"c{n}/L3/{k}": v for k, v in rec.items()})
            mx.eval(out)
    return out


def weights_manifest(path, model):
    """Every tensor the model reads, with the raw-byte sha256 of a sample (see the module docstring)."""
    stored = {}
    for f in sorted(Path(path).glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            for name, t in json.loads(fh.read(n)).items():
                if name != "__metadata__":
                    stored[name] = (f, 8 + n, t)
    out = {}
    for name, _ in tree_flatten(model.parameters()):
        f, base, t = stored[name]
        entry = {"dtype": t["dtype"], "shape": t["shape"]}
        layer = name.split(".")[2] if name.startswith("model.layers.") else None
        if layer in (None, "0", "1", "3") and ".ngram_embedding." not in name:
            begin, end = t["data_offsets"]
            with open(f, "rb") as fh:
                fh.seek(base + begin)
                entry["sha256"] = hashlib.sha256(fh.read(end - begin)).hexdigest()
        out[name] = entry
    return out


def to_files(d):
    """fp32 activations; bool masks as uint8."""
    return {k: (v.astype(mx.uint8) if v.dtype == mx.bool_ else v.astype(F32) if mx.issubdtype(v.dtype, mx.floating)
                else v) for k, v in d.items()}


def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Qwen4-35B-A3B-4bit"
    cache_root = os.environ.get("MLLM_CACHE") or "/Volumes/T5/cache/mllm"
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else f"{cache_root}/golden/qwen4-modules")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = Path(snapshot_download(model_id, local_files_only=True))
    model, config = load_model(path, lazy=True, strict=False,
                               get_model_classes=lambda config: (qwen4_exp.Model, qwen4_exp.ModelArgs))
    eos = model.model.layers[1].ple.ple_embedding.eos_token_id
    ids = prompt_tokens(path, 3003)
    scenarios = {"A": [ids[:600], *[[t] for t in ids[600:603]]], "B": [ids[:300], ids[300:600]],
                 "C": [ids[:3000], *[[t] for t in ids[3000:3003]]]}
    files = {}
    files["A"] = run(model, scenarios["A"])
    h = files["A"]["c0/L3/h_out"]
    mixed = model.model.hyper_connection_mixer(h)
    logits = model.lm_head(mixed).astype(F32)
    top = mx.argsort(-logits, axis=-1)[..., :64]
    files["A"].update({"mixer_out": mixed, "logits_ids": top.astype(mx.int32),
                       "logits_top64": mx.take_along_axis(logits, top, axis=-1),
                       "logsumexp": mx.logsumexp(logits, axis=-1)})
    files["B"] = {k: v for k, v in run(model, scenarios["B"]).items()
                  if k.startswith("c0/") and "/state/" in k or k.startswith("c1/")}
    files["C"] = run(model, scenarios["C"], attention_only=True)
    # D: EOS in the middle of the sequence, empty cache
    d_ids = ids[:20] + [eos] + ids[20:39]
    emb = model.model.layers[1].ple.ple_embedding
    rows, e = ngram_rows(emb, mx.array(d_ids)[None], None)
    files["D"] = {"ids": mx.array(d_ids, mx.int32)[None], "mults": emb._mults, "sizes": emb._sizes,
                  "offsets": emb._offsets, "ngram_rows": rows, "ngram_emb": e}
    scenarios["D"] = [d_ids]
    for name, d in files.items():
        mx.eval(d)
        mx.save_safetensors(str(out_dir / f"{name}.safetensors"), to_files(d))
    (out_dir / "meta.json").write_text(json.dumps({"model": model_id, "tokens": scenarios, "eos": eos}))
    (out_dir / "weights.json").write_text(json.dumps(weights_manifest(path, model), indent=0))
    for f in sorted(out_dir.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:8.1f} MB  sha256 {hashlib.sha256(f.read_bytes()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
