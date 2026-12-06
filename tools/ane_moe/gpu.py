"""The GPU side of one Qwen4-35B-A3B linear-attention layer in MLX (4-bit, group 64), random weights, uniform routing.

  .venv/bin/python tools/ane_moe/gpu.py                 # per-part times at S = 512, 1024
  .venv/bin/python tools/ane_moe/gpu.py --loop SECONDS  # experts + recurrence at S=1024 in a loop, to run next to
                                                        # tools/ane_time.swift (prints "ready" once warm)
Results 2026-12-06, S=1024, two runs: projections qkv/z/out 14.3-14.7 ms, routed experts (gather_qmm, 2.9-3.7
TFLOPS) 14.0-17.6, one hyper-connection + inject ~3, recurrence 2.0-2.1; whole layer 36-42.
"""
import sys
import time

import numpy as np
import mlx.core as mx

H, HC, LR, E, K, I_MOE, I_SH = 2048, 4, 256, 256, 8, 512, 512
NK, NV, DK, DV = 16, 32, 128, 128
QKV, Z = 2 * NK * DK + NV * DV, NV * DV


def rand(*shape, scale=1.0):
    return (mx.random.normal(shape) * scale).astype(mx.bfloat16)


def quantized(n, k):
    return tuple(mx.quantize(rand(n, k, scale=k ** -0.5), group_size=64, bits=4))


def mm(x, w):
    if isinstance(w, tuple):
        return mx.quantized_matmul(x, *w, transpose=True, group_size=64, bits=4)
    return x @ w.T


def silu(x):
    return x * mx.sigmoid(x)


def hc_weights():
    return {"g": mx.ones(H, mx.bfloat16), "down": quantized(LR + HC, HC * H), "up": quantized(HC * H, LR)}


W = {"out": quantized(H, Z), "qkv": quantized(QKV, H), "z": quantized(Z, H), "b": rand(NV, H), "a": rand(NV, H),
     "hc_mlp": hc_weights(), "hc_attn": hc_weights(), "router": rand(E, H), "sh_gate": quantized(I_SH, H),
     "sh_up": quantized(I_SH, H), "sh_down": quantized(H, I_SH), "sh_g": rand(1, H)}
GU = tuple(a.reshape(E, 2 * I_MOE, -1) for a in quantized(E * 2 * I_MOE, H))  # experts' gate+up [E, 1024, H]
DN = tuple(a.reshape(E, H, -1) for a in quantized(E * H, I_MOE))  # experts' down [E, H, 512]


def hyper(h, p):
    S = h.shape[0]
    normed = mx.fast.rms_norm(h.reshape(S, HC, H), p["g"], 1e-6)
    down = mm(normed.reshape(S, -1), p["down"])
    w = mx.sigmoid(mm(silu(down[:, :LR] / HC), p["up"]))
    return (w.reshape(S, HC, H) * normed).mean(axis=1), 2 * mx.sigmoid(down[:, LR:] / HC)


def inject(h, x, inj):
    return h + (x[:, None, :] * inj[:, :, None]).reshape(h.shape[0], -1)


def part_a(h, o, inj):  # what the ANE's call A does
    h = inject(h, mm(o, W["out"]), inj)
    mixed, inj2 = hyper(h, W["hc_mlp"])
    logits = mm(mixed.astype(mx.float32), W["router"].astype(mx.float32))
    shared = mm(silu(mm(mixed, W["sh_gate"])) * mm(mixed, W["sh_up"]), W["sh_down"]) * mx.sigmoid(mm(mixed, W["sh_g"]))
    return h, mixed, inj2, logits, shared


def part_b(h, moe, inj):  # what the ANE's call B does
    h = inject(h, moe, inj)
    x, inj2 = hyper(h, W["hc_attn"])
    return h, inj2, mm(x, W["qkv"]), mm(x, W["z"]), mm(x, W["b"]), mm(x, W["a"])


def experts(x, idx):
    """Routed experts as mlx-lm's SwitchGLU runs prefill: the S*K pairs sorted by expert, then gather_qmm."""
    S = x.shape[0]
    flat = idx.flatten()
    order = mx.argsort(flat)
    xs, e = x[order // K][:, None, :], flat[order]
    gu = mx.gather_qmm(xs, *GU, rhs_indices=e, transpose=True, group_size=64, bits=4, sorted_indices=True)
    g, u = mx.split(gu, 2, axis=-1)
    y = mx.gather_qmm(silu(g) * u, *DN, rhs_indices=e, transpose=True, group_size=64, bits=4, sorted_indices=True)
    return y.squeeze(1)[mx.argsort(order)].reshape(S, K, H).sum(axis=1)


def recurrence(S):
    from mlx_lm.layers.recurrent import gated_delta_update
    qk, v, a = rand(1, S, NK, DK), rand(1, S, NV, DV), rand(1, S, NV)
    A_log, dt = mx.zeros(NV), mx.ones(NV)
    return lambda: gated_delta_update(qk, qk, v, a=a, b=a, A_log=A_log, dt_bias=dt, state=None, use_kernel=True)[0]


def timed(fn, seconds=1.5):
    for _ in range(3):
        mx.eval(fn())
    t, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end or len(t) < 5:
        s = time.perf_counter()
        mx.eval(fn())
        t.append(time.perf_counter() - s)
    return float(np.median(t)) * 1e3, len(t)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--loop":
        S = 1024
        x, idx, rec = rand(S, H, scale=0.5), mx.random.randint(0, E, (S, K)), recurrence(S)
        f = lambda: [experts(x, idx), rec()]
        mx.eval(f())
        print("ready", flush=True)
        ms, n = timed(f, float(sys.argv[2]))
        print(f"GPU experts + recurrence S={S}: {ms:6.2f} ms median ({n} runs)")
        return
    for S in (512, 1024):
        h, o, inj, x = rand(S, HC * H, scale=0.5), rand(S, Z, scale=0.5), rand(S, HC), rand(S, H, scale=0.5)
        idx = mx.random.randint(0, E, (S, K))
        a, _ = timed(lambda: part_a(h, o, inj))
        b, _ = timed(lambda: part_b(h, x, inj))
        p, _ = timed(lambda: [mm(x, W["qkv"]), mm(x, W["z"]), mm(o, W["out"])])
        hc, _ = timed(lambda: [inject(h, x, inj), *hyper(h, W["hc_mlp"])])
        e, _ = timed(lambda: experts(x, idx))
        r, _ = timed(recurrence(S))
        print(f"S={S}: A {a:.2f} ms, B {b:.2f} (projections qkv/z/out {p:.2f}, one hyper-connection + inject {hc:.2f})"
              f" | experts {e:.2f} | recurrence {r:.2f} | layer {a + b + e + r:.2f}", flush=True)


if __name__ == "__main__":
    main()
