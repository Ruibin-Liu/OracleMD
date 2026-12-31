"""Production HREX driver (M3, spec section 8) on the batch GPU engine.

Semantics (all from the reference implementation, opus/hrex.py, which
stays the oracle for the host-side decisions):
  - 2 x N independent networks (spec 8.2); Gibbs all-pairs WITHIN a
    network, never across; exchange step == energy step (B9) using the
    CURRENT conformations under candidate states;
  - exchange lambda (state), never coordinates (spec 8.1): x, v, RNG
    streams stay in their slots (pillar 3: the device noise keys on
    (seed, step, atom, SLOT) -- the swap only permutes the lam buffer
    CONTENTS, so neither the RNG streams nor the captured CUDA graphs
    are disturbed: the lam pointer never changes);
  - u_kn: state-indexed rows, sample columns; the per-slot samples are
    labeled with the state the slot held at sample time (the
    permutation log in the schema carries the provenance).

The energy_fn hook (x_host (n, R, 3), lams (K,)) -> U (K, R) kJ/mol is
the quadratic-expansion seam (spec Q-007/B9): the harmonic fixture
supplies the closed form; real alchemical systems plug the C3
quadratic expansion there (later M3 work).
"""
from __future__ import annotations

import numpy as np

from opus.hrex import SlotStateTable, gibbs_pairwise_swap


class HrexRunner:
    """Drives window loop + Gibbs swaps + u_kn accumulation.

    runner: callable(x, v, step0, k) -> flags (int); wrap md_window or
    GraphWindow.run (both keep the call contract; the driver uses the
    production pairs=None list path when the wrapper does).
    """

    def __init__(self, ctx, lams, kT, runner, seed=0, energy_fn=None,
                 n_networks=2):
        self.ctx = ctx
        self.table = SlotStateTable(np.asarray(lams, dtype=float),
                                    n_networks=n_networks)
        self.beta = 1.0 / float(kT)
        self.seed = int(seed)
        self.energy_fn = energy_fn
        self.runner = runner
        self.n_states = self.table.n_states
        self.R = self.n_states          # one slot per state at t=0
        self.n_swaps = 0
        self.n_tries = 0
        self.flags = []
        # per-state samples: each entry is a full column U[:, slot_r]
        # (kJ/mol under EVERY state) plus the own-state energy series
        self.ukn_cols = []             # list of (K,) columns, provenance
        self.col_state = []            # state of the slot that produced it

    # -- hooks -----------------------------------------------------
    def set_energy_fn(self, fn):
        self.energy_fn = fn

    def _U(self, x):
        import cupy as cp
        xh = cp.asnumpy(x).reshape(self.ctx.n, self.R, 3)
        if self.energy_fn is None:
            raise RuntimeError("energy_fn required for swaps/u_kn")
        return self.energy_fn(xh, self.table.lams)

    # -- main loop -------------------------------------------------
    def run(self, x, v, step0, n_windows, K, swap_every_windows=1,
            sample_every_windows=1, burnin_windows=0):
        """Run n_windows K-step windows.

        Swaps at window boundaries (every swap_every_windows); u_kn
        sample columns collected every sample_every_windows after
        burnin_windows.  The device lam buffer is kept in sync with
        table.slot_lams after every accepted swap (content-only).
        """
        import cupy as cp
        if self.ctx._lam_dev is None:
            raise RuntimeError("ctx.attach_lam() before HrexRunner.run")
        step = step0
        for w in range(n_windows):
            f = self.runner(x, v, step, K)
            self.flags.append(f)
            step += K
            want_swap = ((w + 1) % swap_every_windows == 0)
            want_sample = (w >= burnin_windows
                           and (w - burnin_windows) % sample_every_windows
                           == 0)
            if want_swap or want_sample:
                U = self._U(x)      # (K, R) current conformations
                if want_sample:
                    for r in range(self.R):
                        st = int(self.table.slot_to_state[r])
                        self.ukn_cols.append(U[:, r].copy())
                        self.col_state.append(st)
                if want_swap:
                    self.n_swaps += gibbs_pairwise_swap(
                        self.table, U, self.beta, step, self.seed)
                    m = self.n_states // self.table.n_networks
                    self.n_tries += self.table.n_networks * (m * (m - 1) // 2)
                    # state moves, pointer stays: content-only update
                    self.ctx.update_lam(self.table.slot_lams)

    # -- MBAR interface ---------------------------------------------
    def ukn_matrix(self):
        """(K, N) u_kn + (K,) N_k for pymbar (state-labeled samples)."""
        cols = self.ukn_cols
        if not cols:
            raise RuntimeError("no samples collected")
        u_kn = np.stack(cols, axis=1)          # (K, N)
        N_k = np.bincount(np.asarray(self.col_state),
                          minlength=self.n_states)
        return u_kn, N_k

    def own_state_energy(self, k):
        """Energy series of state k's own samples (KS/A7b marginal)."""
        out = []
        for c, st in zip(self.ukn_cols, self.col_state):
            if st == k:
                out.append(c[k])
        return np.asarray(out)


def harmonic_energy_fn(bij, r0, k0, dk):
    """Closed-form U for ONE alchemical harmonic bond (the A7 fixture).

    U[k, r] = 0.5 * (k0 + lam_k*dk) * (r_r - r0)^2 — linear in lambda
    per conformation (the C=0 case of the quadratic expansion).
    """
    i, j = int(bij[0][0]), int(bij[0][1])
    r0v = float(r0[0])
    k0v = float(k0[0])
    dkv = float(dk[0])

    def fn(xh, lams):
        d = xh[j] - xh[i]                     # (R, 3)
        r = np.sqrt((d * d).sum(-1))          # (R,)
        ks = k0v + np.asarray(lams) * dkv     # (K,)
        return 0.5 * ks[:, None] * (r[None, :] - r0v) ** 2

    return fn
