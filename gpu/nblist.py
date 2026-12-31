"""Device-side union neighbor-list builder (M2 production item).

Spec 5.2: "构建用全体副本坐标并集(超集保证)" -- the shared list must
contain every pair (i, j) whose torus distance is within rc+skin in ANY
replica (union semantics; gpu.step.brute_pairs_vec is the O(n^2 R) host
oracle for exactly this).  This module is the O(n) device version:

  nb_delta   delta[a] = max_r torus ||x[a,r,:] - x[a,0,:]||_2  (the
             Euclidean replica spread of atom a; one reduction pass.
             MUST be the L2 torus metric -- the triangle prune chains
             d(a_0,j_0) <= d(a_0,a_r) + d(a_r,j_r) + d(j_r,j_0), so an
             L-infinity delta would under-bound and over-prune)
  nb_cellid  replica-0 cell ids (cell size = range + 2*delta_max + eps;
             per-axis cell count floor(L/cell), min 1) + cupy stable
             argsort -> (order, cell start, cell end)
  nb_scan    one WARP per atom: scan the 27 neighbour cells of a's
             replica-0 cell; per candidate j (same molecule j//3 ==
             a//3 excluded, matching the callers' convention):

                 d0 = torus dist(a_0, j_0)
                 prune if d0 > range + delta[a] + delta[j]
                     (triangle: min_r d(a_r, j_r) >= d0 - da - dj, so
                     pruned pairs are provably outside the union)
                 else emit if any r has d(a_r, j_r) <= range

             warp-ballot compaction into row a; two passes (count with
             cap==0, then emit) give exact capacity.

Correctness notes:
  - The triangle prune is exact (torus metric), and its fp boundary
    slack is covered BY DESIGN: a pair that matters (within rc) has
    d0 <= rc + da + dj, i.e. 0.35 nm of margin against the prune
    bound range + da + dj -- the skin exists exactly for this.  Pairs
    in [rc, range] contribute exactly +0 in the force kernel (pillar
    5, masking rule 1), so list-boundary flips are bitwise-neutral.
  - The per-atom Q24.40 accumulation is integer-exact and
    order-independent, so the row order (ballot order) carries no
    semantics; determinism of the order comes from the stable sort.
  - Molecule = 3 consecutive atoms (a//3): the ctx is water-tile
    built (q/sig/eps tiled by 3).  A future solute topology needs the
    exclusion table generalized at the ingest layer.

Cost model (e0q-scale, N=60k, R=48, near-identical replicas): the r=0
distance + triangle prune rejects ~95% of candidates after one
evaluation; only the delta shell needs the per-replica loop.  The
count and emit passes run the same scan (~2x filter loads, no scratch
buffer).
"""
from __future__ import annotations

import numpy as np

_SRC = r"""
extern "C" __global__ void nb_delta(
        const double* x, const long long n, const int R,
        const double Lx, const double Ly, const double Lz,
        double* delta) {
    long long a = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n) return;
    const double Lc[3] = {Lx, Ly, Lz};
    double best = 0.0;
    const double* xa = x + a * (long long)(3 * R);
    for (int r = 1; r < R; ++r) {
        double s2 = 0.0;
        for (int c = 0; c < 3; ++c) {
            double d = xa[(long long)r * 3 + c] - xa[c];
            d -= Lc[c] * floor(d / Lc[c] + 0.5);
            s2 += d * d;
        }
        const double dd = sqrt(s2);
        if (dd > best) best = dd;
    }
    delta[a] = best;
}

extern "C" __global__ void nb_cellid(
        const double* x, const long long n, const int R,
        const double inv_cs,
        const int nx, const int ny, const int nz,
        int* cid) {
    long long a = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n) return;
    const double* xa = x + a * (long long)(3 * R);
    int kx = (int)(xa[0] * inv_cs);
    int ky = (int)(xa[1] * inv_cs);
    int kz = (int)(xa[2] * inv_cs);
    if (kx >= nx) kx = nx - 1;
    if (ky >= ny) ky = ny - 1;
    if (kz >= nz) kz = nz - 1;
    if (kx < 0) kx = 0;
    if (ky < 0) ky = 0;
    if (kz < 0) kz = 0;
    cid[a] = (int)((kx * (long long)ny + ky) * (long long)nz + kz);
}

extern "C" __global__ void nb_scan(
        const double* x, const long long n, const int R,
        const double Lx, const double Ly, const double Lz,
        const double* delta,
        const int* order, const int* cs, const int* ce,
        const int nx, const int ny, const int nz,
        const double inv_cs,
        const double range, const double range2,
        int* nlist, int* ncnt, const int cap) {
    // one WARP per atom; cap == 0 -> count-only pass (no writes).
    // All 32 lanes iterate every loop trip uniformly so the
    // __ballot_sync masks stay full (no early lane exit).
    const int warps = blockDim.x >> 5;
    const int a = blockIdx.x * warps + (int)(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (a >= n) return;
    const double Lc[3] = {Lx, Ly, Lz};
    const double* xa = x + a * (long long)(3 * R);
    const double da = delta[a];
    int k[3];
    k[0] = (int)(xa[0] * inv_cs);
    k[1] = (int)(xa[1] * inv_cs);
    k[2] = (int)(xa[2] * inv_cs);
    if (k[0] >= nx) k[0] = nx - 1;
    if (k[1] >= ny) k[1] = ny - 1;
    if (k[2] >= nz) k[2] = nz - 1;
    if (k[0] < 0) k[0] = 0;
    if (k[1] < 0) k[1] = 0;
    if (k[2] < 0) k[2] = 0;
    const int mol_a = a / 3;
    // per-axis offset ranges: with ncl < 3 the +-1 offsets fold onto
    // the same cell mod ncl (ncl==2: -1 == +1; ncl==1: all fold to 0)
    // and a naive 27-cell scan would emit the same pair multiple
    // times (sets dedupe, forces do not -- Q24.40 integer accumulation
    // double-counts).  Folded ranges: ncl>=3 -> {-1,0,1}; ncl==2 ->
    // {0,1}; ncl==1 -> {0}.
    const int lx = (nx >= 3) ? -1 : 0;
    const int hx = (nx >= 2) ? 1 : 0;
    const int ly = (ny >= 3) ? -1 : 0;
    const int hy = (ny >= 2) ? 1 : 0;
    const int lz = (nz >= 3) ? -1 : 0;
    const int hz = (nz >= 2) ? 1 : 0;
    int row = 0;
    for (int dx = lx; dx <= hx; ++dx) {
        for (int dy = ly; dy <= hy; ++dy) {
            for (int dz = lz; dz <= hz; ++dz) {
                const int cx = (k[0] + dx + nx) % nx;
                const int cy = (k[1] + dy + ny) % ny;
                const int cz = (k[2] + dz + nz) % nz;
                const int cell =
                    (int)((cx * (long long)ny + cy) * (long long)nz + cz);
                const int s = cs[cell];
                const int e = ce[cell];
                const int cnt = e - s;
                for (int i = 0; i < cnt; i += 32) {
                    const int idx = s + i + lane;
                    int emit = 0;
                    int j = -1;
                    if (idx < e) {
                        j = order[idx];
                        if (j != a && j / 3 != mol_a) {
                            const double* xj =
                                x + j * (long long)(3 * R);
                            double d0 = 0.0;
                            for (int c = 0; c < 3; ++c) {
                                double d = xj[c] - xa[c];
                                d -= Lc[c] * floor(d / Lc[c] + 0.5);
                                d0 += d * d;
                            }
                            const double thr = range + da + delta[j];
                            if (d0 <= thr * thr) {
                                if (d0 <= range2) {
                                    emit = 1;
                                } else {
                                    for (int r = 1; r < R; ++r) {
                                        double d2 = 0.0;
                                        for (int c = 0; c < 3; ++c) {
                                            double d =
                                                xj[(long long)r * 3 + c]
                                                - xa[(long long)r * 3 + c];
                                            d -= Lc[c]
                                                * floor(d / Lc[c] + 0.5);
                                            d2 += d * d;
                                        }
                                        if (d2 <= range2) {
                                            emit = 1;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    const unsigned bal =
                        __ballot_sync(0xffffffffu, emit);
                    if (emit && cap > 0) {
                        const int below =
                            __popc(bal & ((1u << lane) - 1u));
                        nlist[(long long)a * cap + row + below] = j;
                    }
                    row += __popc(bal);
                }
            }
        }
    }
    if (lane == 0) ncnt[a] = row;
}
"""

_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        import cupy as cp
        _MOD = cp.RawModule(code=_SRC, options=("-fmad", "false"))
    return _MOD


def build_union_list(x3, box, range_, out_nlist=None, out_ncnt=None):
    """Build the union neighbor list on device.

    x3: (n, R, 3) contiguous cupy f64.  box: 3x3 diagonal-like array
    (diag used).  range_: rc + skin.  Returns (nlist, ncnt) device
    arrays: nlist is out_nlist itself when its capacity suffices (the
    graph path needs the pointer identity), else a fresh (n, maxncnt)
    int32 array; ncnt (n,) int32 always writes into out_ncnt when
    given.  Rows are unordered; same input -> same output (stable
    sort + deterministic kernels).
    """
    import cupy as cp
    m = _mod()
    n, R, _ = x3.shape
    x = x3.reshape(-1)
    Ld = np.asarray(box, dtype=np.float64).diagonal()
    Lx, Ly, Lz = float(Ld[0]), float(Ld[1]), float(Ld[2])

    delta = cp.empty(n)
    _blk = 256
    _grid = (int((n + _blk - 1) // _blk), 1, 1)
    m.get_function("nb_delta")(
        _grid, (_blk, 1, 1),
        (x, np.int64(n), np.int32(R), Lx, Ly, Lz, delta))
    dmax = float(delta.max())

    cell = range_ + 2.0 * dmax + 1e-9
    inv_cs = 1.0 / cell
    nx = max(1, int(Lx / cell))
    ny = max(1, int(Ly / cell))
    nz = max(1, int(Lz / cell))

    cid = cp.empty(n, dtype=cp.int32)
    m.get_function("nb_cellid")(
        _grid, (_blk, 1, 1),
        (x, np.int64(n), np.int32(R), inv_cs,
         np.int32(nx), np.int32(ny), np.int32(nz), cid))

    order = cp.argsort(cid, kind="stable").astype(cp.int32)
    scid = cid[order]
    ncell = nx * ny * nz
    cs = cp.searchsorted(
        scid, cp.arange(ncell)).astype(cp.int32)
    ce = cp.searchsorted(
        scid, cp.arange(1, ncell + 1)).astype(cp.int32)

    ncnt = out_ncnt
    if ncnt is None:
        ncnt = cp.empty(n, dtype=cp.int32)
    dummy = cp.zeros(1, dtype=cp.int32)
    warps = 8
    g2 = (int((n + warps - 1) // warps), 1, 1)
    scan = m.get_function("nb_scan")
    rng2 = range_ * range_
    # pass 1: count only (cap == 0, dummy pointer never dereferenced)
    scan(g2, (warps * 32, 1, 1),
         (x, np.int64(n), np.int32(R), Lx, Ly, Lz, delta,
          order, cs, ce, np.int32(nx), np.int32(ny), np.int32(nz),
          inv_cs, range_, rng2, dummy, ncnt, np.int32(0)))
    maxncnt = int(ncnt.max())
    if maxncnt < 1:
        maxncnt = 1

    nlist = None
    cap = 0
    if out_nlist is not None and out_nlist.shape[0] == n \
            and out_nlist.shape[1] >= maxncnt:
        nlist = out_nlist
        cap = int(out_nlist.shape[1])
    if nlist is None:
        nlist = cp.empty((n, maxncnt), dtype=cp.int32)
        cap = maxncnt
    # pass 2: emit
    scan(g2, (warps * 32, 1, 1),
         (x, np.int64(n), np.int32(R), Lx, Ly, Lz, delta,
          order, cs, ce, np.int32(nx), np.int32(ny), np.int32(nz),
          inv_cs, range_, rng2, nlist, ncnt, np.int32(cap)))
    return nlist, ncnt
