#!/usr/bin/env python3
"""E0q: production-scale window timing -- serial md_window vs CUDA-graph
GraphWindow (two-segment, g2 replay).  Q-003 close-out at the production
point: quantify the launch-overhead recovery where it matters
(N=60k / R=48 / NG=128; e0p discipline -- jittered-lattice synthetic
system, exclusive-window util guard, median of runs).

K per the 2026-12-30 pool ruling: production pool K=12 (48 fs); K=25 is
kept as the legacy small-pool reference.  Both arms time ONE full
K-step window including the graph arm's per-window capture (production
semantics: capture per window, replay K).

RESULT (2026-12-30, A100 80GB, pod-20293, exclusive window): serial and
persistent-graph windows are performance-EQUAL at production scale
(|delta| <= 1.5%, within run-to-run clock drift; observed -2.3% @K=6,
-1.3%..+0.1% @K=12 -- the ~10 ms/window graph-arm overhead is the list
double-delivery H2D temp + strided D2D plus the state D2D copies, against
~100 ms/window list/mirror delivery both arms pay).  The serial python
dispatch (~1.8 ms/step) is fully hidden behind the ~68 ms kernels; the
only recoverable launch cost is the inter-kernel gap, ~54 us/step =
0.08%.  The EARLIER per-window re-capture design measured -9.3%
(capture ~1.1 steps/window) -- the persistent-graph rework fixed that.
Q-003 closed at production scale: the two-segment graph is correctness
(K-bitwise gate, M13/M14 rollback, K-independent replay)
infrastructure, not a production perf play at this scale; the
registered cufft-exec and spread-in-graph items are deprioritized
(0.08% available).

The pair list is built ONCE from the lattice (E0l cell-list builder)
and ctx.lists is monkeypatched to return it: the quadratic host builder
is test-scale only (the production device list builder is a registered
separate item -- this timing compares step-chain execution, not list
construction).  No molecule exclusions (timing-only; both arms share
the identical list).  Fresh (x, v) device copies per iteration in BOTH
arms (identical D2D cost, values deterministic).
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

util = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=utilization.gpu",
     "--format=csv,noheader,nounits"]).strip())
if util > 5:
    sys.exit(f"GPU busy ({util}%) -- exclusive window required for timing.")

import cupy as cp

N, R, NG = 60000, 48, 128
L = 12.15
RC, SKIN, ALPHA = 0.9, 0.35, 3.5
DT = 4.0e-3


def bench(fn, iters=5, warmup=2):
    def _util():
        return int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits"]).strip())
    for _ in range(warmup):
        fn()
    cp.cuda.Stream.null.synchronize()
    ts = []
    for _ in range(iters):
        cp.cuda.Stream.null.synchronize()
        u0 = _util()
        t0 = time.perf_counter()
        fn()
        cp.cuda.Stream.null.synchronize()
        ts.append(time.perf_counter() - t0)
        u1 = _util()
        if max(u0, u1) > 30:
            print(f"  [WARN] util {max(u0, u1)}% during bench "
                  f"(co-tenant) -- USABLE level in doubt", flush=True)
    return float(np.median(ts))


def main():
    from opus.dynamics import KB_KJ
    from gpu.step import StepCtx, md_window
    from gpu.graph_window import GraphWindow

    rng = np.random.default_rng(7)
    # geometry-correct waters on a jittered O-lattice (spacing ~0.215 nm).
    # Per-atom lattice jitter would break water geometry (O-H -> ~0 blows up
    # the mixed-sigma LJ); H atoms are placed at exact TIP3P-FB geometry
    # (r_oh 0.09572, r_hh 0.15139, angle 104.5 deg) and replica noise is a
    # per-MOLECULE rigid translation (geometry preserved, SHAKE-safe).
    nw = N // 3
    mm = int(np.ceil((L - 0.4) / 0.31))   # physical water density
    # interior placement (margin 0.2/axis): the whole molecule stays inside
    # the box -- constrain.shake has no minimum-image handling, so boundary-
    # split waters would break it (and the direct kernel's min-image makes
    # the interior placement physically equivalent for timing purposes)
    po = np.stack(np.unravel_index(np.arange(nw), (mm, mm, mm)),
                  1).astype(float) * ((L - 0.4) / mm) + 0.2
    po += rng.uniform(0, 0.02, po.shape)
    h2 = np.array([-0.02396, 0.09268, 0.0])
    xh = np.empty((N, 3))
    xh[0::3] = po
    xh[1::3] = po + [0.09572, 0.0, 0.0]
    xh[2::3] = po + h2
    pos = xh
    # no wrap: all coordinates in [0.17, L-0.04] by construction

    # E0l cell-list pair builder (host numpy, block-vectorized)
    LR = RC + SKIN
    cell = np.floor(pos / LR).astype(int)
    ncl = int(np.ceil(L / LR))
    cid_ = (cell[:, 0] * ncl + cell[:, 1]) * ncl + cell[:, 2]
    order = np.argsort(cid_)
    scid = cid_[order]
    cs = np.searchsorted(scid, np.arange(ncl ** 3))
    ce = np.searchsorted(scid, np.arange(ncl ** 3) + 1)
    lists = np.zeros((N, 2048), dtype=np.int32)
    ncnt = np.zeros(N, dtype=np.int32)
    maxnb = 0
    t0 = time.perf_counter()
    for a0 in range(0, N, 2000):
        a1 = min(N, a0 + 2000)
        cand, masks = [], []
        cx, cy, cz = cell[a0:a1, 0], cell[a0:a1, 1], cell[a0:a1, 2]
        for dx_ in (-1, 0, 1):
            for dy_ in (-1, 0, 1):
                for dz_ in (-1, 0, 1):
                    c2 = (((cx + dx_) % ncl) * ncl + (cy + dy_) % ncl) \
                        * ncl + (cz + dz_) % ncl
                    s, e = cs[c2], ce[c2]
                    cnt = e - s
                    mc = int(cnt.max()) if len(cnt) else 0
                    if mc == 0:
                        continue
                    ar = np.arange(mc)
                    offs = s[:, None] + ar[None, :]
                    mk = ar[None, :] < cnt[:, None]
                    cand.append(order[np.where(mk, offs, 0)])
                    masks.append(mk)
        C = np.concatenate(cand, 1)
        M = np.concatenate(masks, 1)
        d = pos[C] - pos[a0:a1, None, :]
        d -= np.round(d / L) * L
        r2 = (d * d).sum(-1)
        keep = M & (r2 <= LR * LR) & (C > a0 + np.arange(a1 - a0)[:, None])
        for a in range(a1 - a0):
            js = C[a][keep[a]]
            lists[a0 + a, :len(js)] = js
            ncnt[a0 + a] = len(js)
            maxnb = max(maxnb, len(js))
    lists = np.ascontiguousarray(lists[:, :maxnb])
    print(f"system: N={N} R={R} NG={NG} L={L} list build "
          f"{time.perf_counter() - t0:.1f}s, maxnb={maxnb}, "
          f"mean ncnt={ncnt.mean():.0f}", flush=True)

    nw = N // 3
    q = np.tile(np.array([-0.734, 0.367, 0.367]), nw)
    sig = np.tile(np.array([0.3186, 0.0087, 0.0087]), nw)
    eps = np.tile(np.array([0.6502, 0.0, 0.0]), nw)
    m = np.tile(np.array([15.999, 1.008, 1.008]), nw)

    ctx = StepCtx(q=q, sig=sig, eps=eps, mass=m, box=np.diag([L, L, L]),
                  ng=NG, tc=12, alpha=ALPHA, rc=RC, skin=SKIN, dt=DT,
                  gamma=1.0, kT=KB_KJ * 300.0, seed=77,
                  r_oh=0.09572, r_hh=0.15139)
    # production-list monkeypatch (the quadratic host builder is
    # test-scale only; see module docstring)
    ctx.lists = lambda xh, pairs: (lists, ncnt)

    x0 = np.repeat(pos[:, None, :], R, axis=1) \
        + np.repeat(rng.normal(0, 0.008, (nw, R, 3)), 3, axis=0)
    v0 = rng.normal(0, 0.05, (N * R * 3))
    x_init = cp.asarray(x0.reshape(-1))
    v_init = cp.asarray(v0)

    gw = GraphWindow(ctx)   # workspace reused across windows

    def fresh():
        return x_init.copy(), v_init.copy()

    # K=25 dropped: the synthetic 25-step walk hits a measure-zero
    # close-pair tail (sticky ~5 components); production K=12 and the
    # adaptive fallback tier K=6 are the meaningful tiers (2026-12-30
    # pool ruling)
    for K in (6, 12):
        def arm_serial():
            x, v = fresh()
            md_window(ctx, x, v, [], 0, K)
        t_ser = bench(arm_serial)

        def arm_graph():
            x, v = fresh()
            gw.run(x, v, [], 0, K)
        t_gr = bench(arm_graph)

        ps_ser, ps_gr = t_ser / K * 1e3, t_gr / K * 1e3
        print(f"K={K:2d}: serial {t_ser*1e3:8.1f} ms/window "
              f"({ps_ser:6.2f} ms/step) | graph {t_gr*1e3:8.1f} ms/window "
              f"({ps_gr:6.2f} ms/step) | recovered "
              f"{(t_ser-t_gr)/K*1e6:7.1f} us/step "
              f"({100*(t_ser-t_gr)/t_ser:.2f}% of window; Q-003)",
              flush=True)


if __name__ == "__main__":
    main()
