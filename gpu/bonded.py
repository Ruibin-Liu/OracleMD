"""Alchemical harmonic bond forces on device (M3 production slice).

Q24.40 discipline, mirroring gpu/force_q24.py:
  - per-CONTRIBUTION quantization llrint(f * 2^40), guarded and
    saturated at +/-2^62 (exactly representable; sticky semantics,
    bitwise-portable -- the same clamp force_q24 uses);
  - Newton-3 pairwise: atom i's thread and atom j's thread each
    compute the bond's quantized component independently with opposite
    signs; llrint(-x) == -llrint(x) (round-half-even is symmetric), so
    the pair forces cancel EXACTLY in the int64 accumulator;
  - one thread per (atom, replica) like the direct kernel: the atom's
    bond forces accumulate in int64 registers, then a single
    read-modify-write into fq (ONE writer per slot -> no atomics, no
    arch portability issues with int64 atomicAdd, deterministic).

Buffer contract (DIFFERS from force_q24 on purpose):
  - fq_out: APPEND (read + add + write).  gpu/force_q24.
    direct_forces_q OWNS the buffer lifecycle (fill 0 + write); the
    bond kernel runs AFTER it in the step chain and only accumulates.
  - sticky_out: int atomics, APPEND-ONLY (no fill).  In graph mode the
    window accumulator (cp.add(sticky_win, sticky_step)) must run
    after BOTH the direct and the bond kernel.

Per-slot lambda (spec 4.4/4.5): k_b(lambda_r) = k0[b] + lam[r]*dk[b],
evaluated in-kernel from the FIXED device lam buffer (the HREX swap is
a content permutation -- the pointer never changes, so captured graphs
stay valid; gpu/step.StepCtx.attach_lam/update_lam maintain it).  lam
is indexed BY SLOT: HREX exchanges the state between slots;
coordinates, velocities and RNG streams stay in their slots (8.1).
"""
from __future__ import annotations

import numpy as np

_SRC = r"""
extern "C" __global__ void bond_forces_q(
        const double* x, const int* other, const int* bidx,
        const int* bsgn, const int* acnt, const long long maxab,
        const double* r0, const double* k0, const double* dk,
        const double* lam,
        const long long n, const int R,
        const double Lx, const double Ly, const double Lz,
        const int use_box,
        long long* fq, int* sticky,
        const double scale, const double bnd) {
    const long long idx = (long long)blockIdx.x * blockDim.x
                        + threadIdx.x;
    if (idx >= n * (long long)R) return;
    const int a = (int)(idx / R);
    const int r = (int)(idx - (long long)a * R);
    const double Lc[3] = {Lx, Ly, Lz};
    const double* xa = x + idx * 3;
    long long qacc[3] = {0LL, 0LL, 0LL};
    const int na = acnt[a];
    for (int t = 0; t < na; ++t) {
        const long long m = a * maxab + t;
        const int j = other[m];
        const int b = bidx[m];
        const int sgn = bsgn[m];
        const double* xj = x + (((long long)j * R) + r) * 3;
        double d[3];
        for (int c = 0; c < 3; ++c) {
            d[c] = xj[c] - xa[c];
            if (use_box) {
                d[c] -= Lc[c] * floor(d[c] / Lc[c] + 0.5);
            }
        }
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        const double rr = sqrt(r2);
        if (rr < 1e-12) continue;   // degenerate bond: no force
        const double k = k0[b] + lam[r] * dk[b];
        const double ko = k * (rr - r0[b]) / rr;
        for (int c = 0; c < 3; ++c) {
            double s = sgn * ko * d[c] * scale;
            if (!(fabs(s) <= bnd)) {
                atomicAdd(sticky, 1);
                s = (s > 0.0) ? bnd : -bnd;
            }
            qacc[c] += llrint(s);
        }
    }
    long long* fa = fq + idx * 3;
    fa[0] += qacc[0];
    fa[1] += qacc[1];
    fa[2] += qacc[2];
}
"""

_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        import cupy as cp
        _MOD = cp.RawModule(code=_SRC, options=("-fmad", "false"))
    return _MOD


def bond_atom_map(bij, n):
    """atom -> bond incidence map from the (nb, 2) bond list.

    Returns (other, bidx, bsgn, acnt, maxab): for atom a's t-th entry,
    bond bidx[a, t] connects a to other[a, t] with force sign
    bsgn[a, t] -- which is +1 for BOTH directions: the thread's
    d = x_other - x_self already carries the direction (F_a =
    +k(r-r0)/r * d holds for either endpoint; Newton-3 falls out of
    llrint symmetry).  maxab = the widest row.
    """
    bij = np.asarray(bij, dtype=np.int64)
    n = int(n)
    rows = []
    for a in range(n):
        entries = []
        for b in range(bij.shape[0]):
            i, j = int(bij[b, 0]), int(bij[b, 1])
            if i == a:
                entries.append((j, b, 1))
            elif j == a:
                entries.append((i, b, 1))
        rows.append(entries)
    maxab = max(1, max((len(e) for e in rows), default=0))
    other = np.zeros((n, maxab), dtype=np.int32)
    bidx = np.zeros((n, maxab), dtype=np.int32)
    bsgn = np.zeros((n, maxab), dtype=np.int32)
    acnt = np.zeros(n, dtype=np.int32)
    for a, entries in enumerate(rows):
        acnt[a] = len(entries)
        for t, (j, b, s) in enumerate(entries):
            other[a, t] = j
            bidx[a, t] = b
            bsgn[a, t] = s
    return other, bidx, bsgn, acnt, maxab


def bond_forces_q(x3, amap, r0, k0, dk, lam, box=None,
                  fq_out=None, sticky_out=None):
    """Accumulate alchemical bond forces into fq (Q24.40, append).

    x3: (n, R, 3) device f64 view.  amap: the bond_atom_map tuple
    (device arrays).  r0/k0/dk: (nb,) f64 device.  lam: (R,) f64
    device (per-SLOT state).  box: 3x3 array (diag used; None = no
    min-image).  fq_out: REQUIRED int64 (n*R*3,) accumulator (NOT
    zeroed here -- call after direct_forces_q; see module docstring).
    Returns sticky (int when sticky_out is None, else the buffer).
    """
    import cupy as cp
    m = _mod()
    n, R, _ = x3.shape
    other, bidx, bsgn, acnt, maxab = amap
    x = x3.reshape(-1)
    fq = fq_out
    if fq is None:
        raise ValueError("bond_forces_q requires fq_out "
                         "(append; call after direct_forces_q)")
    if sticky_out is None:
        sticky = cp.zeros(1, dtype=cp.int32)
    else:
        sticky = sticky_out          # append-only, NO fill
    scale = float(1 << 40)
    bnd = float(2.0 ** 62)
    if box is not None:
        Ld = np.asarray(box, dtype=np.float64).diagonal()
        bx = (float(Ld[0]), float(Ld[1]), float(Ld[2]), 1)
    else:
        bx = (0.0, 0.0, 0.0, 0)
    args = (x, other, bidx, bsgn, acnt, np.int64(maxab),
            r0, k0, dk, lam,
            np.int64(n), np.int32(R),
            bx[0], bx[1], bx[2], bx[3],
            fq, sticky, scale, bnd)
    block = 128
    grid = (int((n * R + block - 1) // block),)
    m.get_function("bond_forces_q")(
        grid, (block,), args)
    if sticky_out is None:
        cp.cuda.Stream.null.synchronize()
        return int(cp.asnumpy(sticky)[0])
    return sticky
