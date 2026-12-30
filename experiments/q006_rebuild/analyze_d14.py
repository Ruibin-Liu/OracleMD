import numpy as np
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
for tag in ["b22_dt4_hmr_d14_cuda", "b30_dt4_hmr_d14_cuda",
            "b36_dt4_hmr_d14_cuda", "b84_dt4_hmr_d14_cuda",
            "b30_dt4_hmr_d05_cuda"]:
    z = np.load(R / f"{tag}.npz")
    dt = float(z["dt_fs"]); ep = int(z["ep_len"])
    rs = z["renew_heavy_steps"]
    md = z["mde_heavy"]
    n_ep = len(md) // ep
    w = md[np.arange(n_ep) * ep + 24]      # clean-origin 100 fs window max
    d = float(z["d_primary"])
    p_win = float((w > d).mean())
    pooled48 = 1 - (1 - p_win) ** 48
    n_win = len(md) // int(z["w_len"])
    print(f"{tag}: N={int(z['n_atoms']):6d} heavy={int(z['n_heavy']):6d}")
    print(f"  renew@{d}: n={len(rs)} mean={rs.mean()*dt:.1f}fs "
          f"median={np.median(rs)*dt:.1f}fs p90={np.percentile(rs,90)*dt:.1f}fs "
          f"rate={1000/(rs.mean()*dt):.1f}/ns")
    print(f"  clean-window@100fs: n={len(w)} p50={np.percentile(w,50):.3f} "
          f"p95={np.percentile(w,95):.3f} p99={np.percentile(w,99):.3f} "
          f"P(>{d})={p_win:.3f} -> pooled_R48={pooled48:.3f}")
    print(f"  flags_heavy(sim,censored)={int(z['n_flags_heavy'])}/{n_win} "
          f"= {int(z['n_flags_heavy'])/n_win:.3f}")
