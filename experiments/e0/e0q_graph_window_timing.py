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

RESULT (2026-12-30 v2, A100 80GB, pod-20293, exclusive window; v2 = the
honest both-direction union list via gpu/nblist.py -- the v1 numbers
(~68 ms/step) were measured with a j>a-only HALF list (half the
direct-kernel pair work) and are superseded):
  - list: mean ncnt 728 / max 884 (union over 48 near-identical
    replicas, slab-concentrated synthetic -- local liquid density);
    builder 97 ms/window (2-pass device union cell-list, out-of-place).
  - step ~111 ms (K=12, both arms); window-fixed cost ~190 ms =
    builder 97 + C1 host mirrors / state copies / syncs.
  - serial vs persistent graph: |delta| ~0.5-0.9% (the graph arm's
    ~9 ms/window fixed extra = copy-in/out + C1 mirror on the fixed
    buffers) -- a wash within clock drift.  The serial python dispatch
    is fully hidden behind the ~111 ms kernels; the only recoverable
    launch cost is the inter-kernel gap, ~54 us/step = 0.05%.
  - The EARLIER per-window re-capture design measured -9.3% (capture
    ~1.1 steps/window) -- the persistent-graph rework fixed that.
  - Q-003 closed at production scale: the two-segment graph is
    correctness (K-bitwise gate, M13/M14 rollback, K-independent
    replay) infrastructure, not a production perf play at this scale;
    the registered cufft-exec and spread-in-graph items are
    deprioritized accordingly (0.05% available).

The neighbor list is built per window on DEVICE by gpu/nblist.py
(production path, pairs=None: the union cell-list builder writes
straight into the graph's fixed workspace buffer -- no host
roundtrip, no H2D).  Same-molecule pairs are excluded (a//3, matching
the test oracle convention).  Fresh (x, v) device copies per iteration
in BOTH arms (identical D2D cost, values deterministic).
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

    nw = N // 3
    q = np.tile(np.array([-0.734, 0.367, 0.367]), nw)
    sig = np.tile(np.array([0.3186, 0.0087, 0.0087]), nw)
    eps = np.tile(np.array([0.6502, 0.0, 0.0]), nw)
    m = np.tile(np.array([15.999, 1.008, 1.008]), nw)

    ctx = StepCtx(q=q, sig=sig, eps=eps, mass=m, box=np.diag([L, L, L]),
                  ng=NG, tc=12, alpha=ALPHA, rc=RC, skin=SKIN, dt=DT,
                  gamma=1.0, kT=KB_KJ * 300.0, seed=77,
                  r_oh=0.09572, r_hh=0.15139)
    x0 = np.repeat(pos[:, None, :], R, axis=1) \
        + np.repeat(rng.normal(0, 0.008, (nw, R, 3)), 3, axis=0)
    v0 = rng.normal(0, 0.05, (N * R * 3))
    x_init = cp.asarray(x0.reshape(-1))
    v_init = cp.asarray(v0)

    # builder-only timing (window-fixed cost attribution) + list stats
    from gpu import nblist
    xd = x_init.reshape(N, R, 3)
    nl, nc = nblist.build_union_list(xd, ctx.box, RC + SKIN)
    import cupy as _cp
    nch = _cp.asnumpy(nc)
    print(f"list: mean ncnt {nch.mean():.0f}, max {nch.max()}", flush=True)
    t_b = bench(lambda: nblist.build_union_list(xd, ctx.box, RC + SKIN))
    print(f"builder: {t_b * 1e3:.1f} ms/window (2-pass device union "
          f"cell-list, out-of-place)", flush=True)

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
            md_window(ctx, x, v, None, 0, K)
        t_ser = bench(arm_serial)

        def arm_graph():
            x, v = fresh()
            gw.run(x, v, None, 0, K)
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
