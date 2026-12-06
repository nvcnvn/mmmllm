"""Qwen4-35B-A3B per-layer ANE calls as Core ML models, for tools/ane_time.swift (IOSurface I/O, no CPU copies).

Shapes from Qwen4-35B-A3B's config.json, random fp16 weights. Linears are sliced Cin <= 1024 x Cout <= 4096 like
py/mmmllm/ane.py. Time with ane_time.swift only: Python's predict() copies the I/O and hides the compute (a no-matmul
call with 4 MB in / 16 MB out took 8.5 ms there, 1 ms through IOSurfaces).

  .venv/bin/python tools/ane_moe/build.py OUT_DIR
  swiftc -O tools/ane_time.swift -o OUT_DIR/ane_time
  for m in OUT_DIR/*.mlpackage; do OUT_DIR/ane_time $m 2 | tail -1; done

Models (S = 512, 1024):
  in_{input,baked,io}   x [S, 2048] -> qkv, z, b, a. input: weights are inputs w_*; baked: constants; io: no matmul,
                        same I/O (the I/O cost alone)
  out_{input,baked,io}  x [S, 4096] -> out_proj [S, 2048]
  hc_{reshaped,sliced}  one hyper-connection (GatedResidual) on the 4 streams [S, 4*2048]: reshaped [S, 4, H] +
                        reduce_mean was 59 ms at S=1024, 4 slices 5.3 ms
  callA                 h, o, inject -> out_proj, inject, mlp hyper-connection, router, shared expert
  callB                 h, experts, inject -> inject, attn hyper-connection, qkv/z/b/a projections
Results 2026-12-06 (S=1024): in_baked 3.9 ms, out_baked 1.55 ms (11-13 TFLOPS); callA 7.9 + callB 9.5 ms, 8.3 + 11.3
next to the GPU's experts + recurrence (tools/ane_moe/gpu.py), which took 17.0 ms vs 18.2 alone.
"""
import os
import sys

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Function, Program, types

H, HC, LR, E, I_SH = 2048, 4, 256, 256, 512
QKV, Z, NV = 8192, 4096, 32
rng = np.random.default_rng(0)


def weight(n, k):
    return (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float16)


def pieces(n, cap):
    return list(range(0, n, cap)) + [n]


def lin(x, w, S):
    """x [S, K] @ w[N, K]^T; w is a constant (numpy) or a model input."""
    N, K = w.shape
    co, ci = pieces(N, 4096), pieces(K, 1024)
    xs = [mb.slice_by_index(x=x, begin=[0, ci[k]], end=[S, ci[k + 1]]) for k in range(len(ci) - 1)]
    cols = []
    for j in range(len(co) - 1):
        acc = None
        for k in range(len(ci) - 1):
            if isinstance(w, np.ndarray):
                wp = w[co[j]:co[j + 1], ci[k]:ci[k + 1]]
            else:
                wp = mb.slice_by_index(x=w, begin=[co[j], ci[k]], end=[co[j + 1], ci[k + 1]])
            y = mb.matmul(x=xs[k], y=wp, transpose_y=True)
            acc = y if acc is None else mb.add(x=acc, y=y)
        cols.append(acc)
    return cols[0] if len(cols) == 1 else mb.concat(values=cols, axis=1)


def rms(x, g):  # last axis, as layer_norm over [x, -x]: no fp16 x^2 overflow (py/mmmllm/ane.py)
    n, r = x.shape[-1], len(x.shape)
    d = mb.layer_norm(x=mb.concat(values=[x, mb.mul(x=x, y=np.float16(-1))], axis=-1), axes=[-1], epsilon=1e-6)
    return mb.mul(x=mb.slice_by_size(x=d, begin=[0] * r, size=list(x.shape[:-1]) + [n]), y=g)


GAMMA = np.ones(H, np.float16)


def hc_weights():
    return weight(LR + HC, HC * H), weight(HC * H, LR)


def hc_tail(down_out, up, S):
    w = mb.silu(x=mb.mul(x=mb.slice_by_index(x=down_out, begin=[0, 0], end=[S, LR]), y=np.float16(1 / HC)))
    inj = mb.mul(x=mb.sigmoid(x=mb.mul(x=mb.slice_by_index(x=down_out, begin=[0, LR], end=[S, LR + HC]),
                                        y=np.float16(1 / HC))), y=np.float16(2))
    return mb.sigmoid(x=lin(w, up, S)), inj


def hyper_reshaped(h, S, p):
    down, up = p
    normed = rms(mb.reshape(x=h, shape=[S, HC, H]), GAMMA)
    w, inj = hc_tail(lin(mb.reshape(x=normed, shape=[S, HC * H]), down, S), up, S)
    return mb.reduce_mean(x=mb.mul(x=mb.reshape(x=w, shape=[S, HC, H]), y=normed), axes=[1]), inj


def hyper(streams, S, p):
    """GatedResidual on 4 stream slices [S, H] -> mixed [S, H], inject [S, 4]."""
    down, up = p
    normed = [rms(s, GAMMA) for s in streams]
    d = None
    for j, s in enumerate(normed):
        y = lin(s, down[:, j * H:(j + 1) * H], S)
        d = y if d is None else mb.add(x=d, y=y)
    w, inj = hc_tail(d, up, S)
    mixed = None
    for j, s in enumerate(normed):
        y = mb.mul(x=mb.slice_by_index(x=w, begin=[0, j * H], end=[S, (j + 1) * H]), y=s)
        mixed = y if mixed is None else mb.add(x=mixed, y=y)
    return mb.mul(x=mixed, y=np.float16(1 / HC)), inj


def streams_of(h, S):
    return [mb.slice_by_index(x=h, begin=[0, j * H], end=[S, (j + 1) * H]) for j in range(HC)]


def inject(streams, x, inj, S):
    return [mb.add(x=s, y=mb.mul(x=x, y=mb.slice_by_index(x=inj, begin=[0, j], end=[S, j + 1])))
            for j, s in enumerate(streams)]


P = {"out": weight(H, Z), "hc_mlp": hc_weights(), "hc_attn": hc_weights(), "router": weight(E, H),
     "sh_gate": weight(I_SH, H), "sh_up": weight(I_SH, H), "sh_down": weight(H, I_SH), "sh_g": weight(1, H),
     "qkv": weight(QKV, H), "z": weight(Z, H), "b": weight(NV, H), "a": weight(NV, H)}


def projections(call, mode, S):
    K, outs = {"in": (H, ("qkv", "z", "b", "a")), "out": (Z, ("out",))}[call]
    specs = {"x": (S, K), **({f"w_{n}": P[n].shape for n in outs} if mode == "input" else {})}
    with Function({n: mb.placeholder(shape=s, dtype=types.fp16) for n, s in specs.items()},
                  opset_version=ct.target.macOS15) as fn:
        x, res = fn.inputs["x"], []
        for n in outs:
            N = P[n].shape[0]
            if mode == "io":
                y = mb.slice_by_index(x=mb.tile(x=x, reps=[1, (N + K - 1) // K]), begin=[0, 0], end=[S, N])
                res.append(mb.mul(x=y, y=np.float16(0.5)))
            else:
                res.append(lin(x, fn.inputs[f"w_{n}"] if mode == "input" else P[n], S))
        fn.set_outputs(res)
    prog = Program()
    prog.add_function("main", fn)
    return prog


def spec(*shapes):
    return [mb.TensorSpec(s, dtype=types.fp16) for s in shapes]


def hc_model(kind, S):
    @mb.program(input_specs=spec((S, HC * H)), opset_version=ct.target.macOS15)
    def prog(x):
        if kind == "reshaped":
            return hyper_reshaped(x, S, P["hc_mlp"])
        return hyper(streams_of(x, S), S, P["hc_mlp"])
    return prog


def call_a(S):
    @mb.program(input_specs=spec((S, HC * H), (S, Z), (S, HC)), opset_version=ct.target.macOS15)
    def prog(x, o, inj):
        st = inject(streams_of(x, S), lin(o, P["out"], S), inj, S)
        mixed, inj2 = hyper(st, S, P["hc_mlp"])
        logits = lin(mixed, P["router"], S)
        act = mb.mul(x=mb.silu(x=lin(mixed, P["sh_gate"], S)), y=lin(mixed, P["sh_up"], S))
        shared = mb.mul(x=lin(act, P["sh_down"], S), y=mb.sigmoid(x=lin(mixed, P["sh_g"], S)))
        return mb.concat(values=st, axis=1), mixed, inj2, logits, shared
    return prog


def call_b(S):
    @mb.program(input_specs=spec((S, HC * H), (S, H), (S, HC)), opset_version=ct.target.macOS15)
    def prog(x, moe, inj):
        st = inject(streams_of(x, S), moe, inj, S)
        xn, inj2 = hyper(st, S, P["hc_attn"])
        return (mb.concat(values=st, axis=1), inj2, lin(xn, P["qkv"], S), lin(xn, P["z"], S),
                lin(xn, P["b"], S), lin(xn, P["a"], S))
    return prog


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for S in (512, 1024):
        models = {f"{c}_{m}_s{S}": projections(c, m, S) for c in ("in", "out") for m in ("input", "baked", "io")}
        models.update({f"hc_{k}_s{S}": hc_model(k, S) for k in ("reshaped", "sliced")})
        models.update({f"callA_s{S}": call_a(S), f"callB_s{S}": call_b(S)})
        for name, prog in models.items():
            m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                           minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
            m.save(os.path.join(out, name + ".mlpackage"))
            print(name, flush=True)


if __name__ == "__main__":
    main()
