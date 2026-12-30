#!/usr/bin/env python3
"""监控面板生成器(harness 侧,只读):python3 scripts/monitor.py -> monitor.html

数据源:state.json / config.json / rounds/*/{results.json,table.json,table.md,
mutants/manifest.json,decisions.md,e5_feedback.md,blackbox/,packs/} + verify.py 子进程。
不改动任何红队产物;delegate 规则不受影响。
"""
from __future__ import annotations

import datetime
import html
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent

# harness 维护的悬挂事项(带日期,解决后删除)
NOTES = [
    ("2026-08-26", "蓝队欠账:src/kernels.py 的 K_COULOMB 是 SI 裸数,与 r2 决策①的带单位 oracle 冲突,下次蓝队提交必须改为带单位实现", "blue-debt"),
    ("2026-08-26", "r2 独立发现率 1.0(>0.7):下轮黑盒建议换模型;moonshot key 轮换后 kimi 系优先(见 README 路由审计)", "route"),
]


def esc(s) -> str:
    return html.escape(str(s))


def load(p: pathlib.Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def round_date(rdir: pathlib.Path) -> str:
    t = rdir / "table.md"
    if t.exists():
        m = re.search(r"·\s*(\d{4}-\d{2}-\d{2})", t.read_text())
        if m:
            return m.group(1)
    return datetime.date.fromtimestamp(rdir.stat().st_mtime).isoformat()


def collect_rounds():
    out = []
    for rdir in sorted(ROOT.glob("rounds/*"), key=lambda p: int(p.name) if p.name.isdigit() else 0):
        if not rdir.is_dir() or not (rdir / "results.json").exists():
            continue
        res = load(rdir / "results.json", {})
        tab = load(rdir / "table.json", {})
        man = load(rdir / "mutants" / "manifest.json", {})
        out.append({
            "n": rdir.name,
            "date": round_date(rdir),
            "res": res, "tab": tab,
            "n_mutants": man.get("n_mutants"),
            "n_seeded": man.get("n_seeded_in_lib"),
            "blackbox_tests": len(list((rdir / "blackbox" / "tests").glob("*.py"))),
            "gaps": [g.stem for g in (rdir / "blackbox" / "gaps").glob("*.md")],
            "decided": (rdir / "decisions.md").exists(),
            "e5_feedback": (rdir / "e5_feedback.md").exists(),
            "blackbox_pack": (rdir / "packs" / "blackbox" / "manifest.json").exists(),
            "whitebox_pack": (rdir / "packs" / "whitebox").exists(),
        })
    return out


def run_verify() -> list[tuple[str, bool]]:
    try:
        p = subprocess.run(["python3", str(ROOT / "scripts" / "verify.py")],
                           capture_output=True, text=True, timeout=60)
        checks = []
        for line in p.stdout.splitlines():
            m = re.match(r"\[verify\] (PASS|FAIL)\s+(.*)", line)
            if m:
                checks.append((m.group(2).split(" — ")[0], m.group(1) == "PASS"))
        return checks
    except Exception:
        return []


STATE_CN = {"idle": "空闲", "white_round": "白盒轮", "black_round": "黑盒轮", "user_decision": "待用户决策"}


def main() -> int:
    state = load(ROOT / "state.json", {})
    cfg = load(ROOT / "config.json", {})
    rounds = collect_rounds()
    checks = run_verify()
    now = datetime.datetime.now()

    # cadence
    cad_days = cfg.get("cadence", {}).get("blackbox_round_days", 7)
    bb_dates = [r["date"] for r in rounds if r["blackbox_pack"]]
    last_bb = max(bb_dates) if bb_dates else None
    next_due = (datetime.date.fromisoformat(last_bb) + datetime.timedelta(days=cad_days)).isoformat() if last_bb else "—"

    css = """
    :root{color-scheme:dark}
    *{box-sizing:border-box}
    body{font:14px/1.55 -apple-system,'Noto Sans SC',sans-serif;margin:0;padding:24px;
         background:#0d1117;color:#e6edf3}
    h1{font-size:20px;margin:0 0 4px} h2{font-size:15px;margin:28px 0 10px;color:#9ecbff}
    .sub{color:#8b949e;font-size:12px}
    .cards{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}
    .card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 16px;min-width:150px}
    .card .k{color:#8b949e;font-size:11px;text-transform:uppercase;letter-spacing:.05em}
    .card .v{font-size:20px;font-weight:600;margin-top:2px}
    .pill{display:inline-block;padding:1px 10px;border-radius:99px;font-size:12px;border:1px solid}
    .ok{color:#3fb950;border-color:#238636;background:#0f2417}
    .bad{color:#f85149;border-color:#da3633;background:#2d1113}
    .warn{color:#d29922;border-color:#9e6a03;background:#2b230d}
    table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13px}
    th,td{border:1px solid #30363d;padding:4px 10px;text-align:left;vertical-align:top}
    th{background:#161b22;color:#8b949e;font-weight:600;white-space:nowrap}
    .kill{font-family:ui-monospace,monospace;text-align:center;min-width:34px}
    .k1{background:#1f2f1b;color:#7ee787}.k0{background:#2d1113;color:#6e7681}
    .src-b{color:#79c0ff}.src-k{color:#d2a8ff}.src-w{color:#ffa657}
    .bar{height:8px;border-radius:4px;background:#1f6feb;min-width:2px}
    .note{border-left:3px solid #d29922;padding:6px 12px;margin:6px 0;background:#161b22;border-radius:0 6px 6px 0}
    code{background:#21262d;border-radius:4px;padding:0 5px;font-size:12px}
    """

    H = [f"<!doctype html><html lang=zh><head><meta charset=utf-8><meta http-equiv=refresh content=30>",
         f"<title>OracleMD 双红队监控</title><style>{css}</style></head><body>"]
    st = state.get("state", "?")
    st_cls = {"idle": "ok", "user_decision": "warn", "white_round": "warn", "black_round": "warn"}.get(st, "bad")
    H.append(f"<h1>OracleMD 双红队监控 <span class='pill {st_cls}'>{STATE_CN.get(st, st)}</span></h1>")
    H.append(f"<div class='sub'>生成于 {now:%Y-%m-%d %H:%M:%S} · 每 60s 重生成 · 页面 30s 自刷新 · round {state.get('round')}</div>")

    # 概览卡片
    last = rounds[-1] if rounds else None
    H.append("<div class=cards>")
    H.append(f"<div class=card><div class=k>当前轮次</div><div class=v>R{state.get('round','?')}</div></div>")
    if last:
        s = last["res"].get("summary", {})
        H.append(f"<div class=card><div class=k>种子捕获率 (R{last['n']})</div><div class=v>{s.get('capture_rate_seeded')}</div>"
                 f"<div class=sub>{s.get('seeded_killed')}/{s.get('seeded_total')} 种子</div></div>")
        ind = last["tab"].get("independence")
        over = ind is not None and ind > cfg.get("thresholds", {}).get("max_independence_overlap", 0.7)
        vcol = "#f85149" if over else ""
        H.append(f"<div class=card><div class=k>独立发现率 (R{last['n']})</div><div class='v' style='color:{vcol}'>{ind}</div>"
                 f"<div class=sub>|W∩B|/|W∪B|,阈值 {cfg.get('thresholds',{}).get('max_independence_overlap')}</div></div>")
    all_pass = all(ok for _, ok in checks) and checks
    H.append(f"<div class=card><div class=k>verify E1–E6</div><div class=v>{'✓ ALL PASS' if all_pass else '✗ FAIL'}</div>"
             f"<div class=sub>{len(checks)} checks</div></div>")
    H.append(f"<div class=card><div class=k>黑盒轮 cadence</div><div class=v>{cad_days}d</div>"
             f"<div class=sub>上次 {last_bb or '—'} → 下次 ~{next_due}</div></div>")
    H.append("</div>")

    # verify 明细
    H.append("<h2>verify 约束(E1–E6)</h2><table><tr><th>检查</th><th>状态</th></tr>")
    for name, ok in checks:
        H.append(f"<tr><td>{esc(name)}</td><td><span class='pill {'ok' if ok else 'bad'}'>{'PASS' if ok else 'FAIL'}</span></td></tr>")
    H.append("</table>")

    # 路由
    r = cfg.get("routes", {})
    H.append("<h2>路由(E1)</h2><table><tr><th>角色</th><th>provider</th><th>model</th></tr>")
    for role in ("blue", "whitebox", "blackbox"):
        rr = r.get(role, {})
        H.append(f"<tr><td>{ {'blue':'蓝队/harness','whitebox':'白盒红队','blackbox':'黑盒红队'}[role] }</td>"
                 f"<td><code>{esc(rr.get('provider','∅'))}</code></td><td><code>{esc(rr.get('model','∅'))}</code></td></tr>")
    H.append("</table>")

    # 覆盖表(每轮)
    for rd in reversed(rounds):
        H.append(f"<h2>Round {rd['n']} · {rd['date']}"
                 + (f" · <span class='pill ok'>已决策</span>" if rd["decided"] else "")
                 + (f" · <span class='pill warn'>E5 反馈待下轮</span>" if rd["e5_feedback"] else "")
                 + "</h2>")
        H.append(f"<div class=sub>变异体 {rd['n_mutants']}({rd['n_seeded']} 种子)· 黑盒产物 {rd['blackbox_tests']} 测试 / "
                 f"gaps: {esc(', '.join(rd['gaps']) or '—')}")
        inv = rd["res"].get("invalid_tests") or []
        if inv:
            H.append(f" · <span style='color:#f85149'>invalid: {esc(', '.join(inv))}</span>")
        H.append("</div>")
        doms = rd["tab"].get("domains", [])
        if doms:
            H.append("<table><tr><th>物理域</th><th>状态</th><th>种子</th><th>说明</th></tr>")
            mk = {"已覆盖": "ok", "未覆盖可测": "warn", "未覆盖无oracle": "bad", "双红队皆盲": "bad"}
            for d in doms:
                H.append(f"<tr><td><code>{esc(d['domain'])}</code></td>"
                         f"<td><span class='pill {mk.get(d['state'],'')}'>{esc(d['state'])}</span></td>"
                         f"<td>{d['killed']}/{d['seeded']}</td><td class=sub>{esc(d.get('note',''))}</td></tr>")
            H.append("</table>")
        # 击杀矩阵
        km = rd["res"].get("kill_matrix", {})
        kb = rd["res"].get("killed_by", {})
        if km:
            tests = sorted({t for row in km.values() for t in row})
            def srcc(t):
                return "src-b" if t.startswith("test_") else ("src-k" if t.startswith("blackbox/") else "src-w")
            H.append("<details><summary>击杀矩阵({} × {})<span class=sub> ✕=击杀 · 列色: <span class=src-b>蓝</span>/<span class=src-k>黑</span>/<span class=src-w>白</span></span></summary><table><tr><th>mutant</th>".format(len(km), len(tests)))
            for t in tests:
                H.append(f"<th class='kill {srcc(t)}' title='{esc(t)}'>{esc(t.split('/')[-1].replace('test_','').replace('.py',''))}</th>")
            H.append("<th>死于</th></tr>")
            man = load(ROOT / "rounds" / rd["n"] / "mutants" / "manifest.json", {})
            meta = {m["id"]: m for m in man.get("mutants", [])}
            for mid, row in km.items():
                seed = " 🌱" if meta.get(mid, {}).get("seeded") else ""
                H.append(f"<tr><td><code>{mid}{seed}</code> <span class=sub>{esc(meta.get(mid,{}).get('domain',''))}</span></td>")
                for t in tests:
                    c = "k1" if row.get(t) else "k0"
                    H.append(f"<td class='kill {c}'>{'✕' if row.get(t) else '·'}</td>")
                n = len(kb.get(mid, []))
                H.append(f"<td>{n if n else '<span style=color:#f85149>存活</span>'}</td></tr>")
            H.append("</table></details>")

    # 独立发现率趋势
    inds = [(rd["n"], rd["tab"].get("independence")) for rd in rounds if rd["tab"].get("independence") is not None]
    if inds:
        H.append("<h2>独立发现率趋势</h2>")
        thr = cfg.get("thresholds", {}).get("max_independence_overlap", 0.7)
        for n, v in inds:
            over = v > thr
            H.append(f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0'>"
                     f"<code>R{n}</code><div class='bar' style='width:{int((v or 0)*260)}px;background:{'#f85149' if over else '#1f6feb'}'></div>"
                     f"<span style='color:{'#f85149' if over else '#e6edf3'}'>{v}</span>"
                     f"<span class=sub>{'超阈值,建议换模型' if over else '健康'}</span></div>")

    # 悬挂事项
    H.append("<h2>悬挂事项(harness 维护)</h2>")
    for d, txt, tag in NOTES:
        H.append(f"<div class=note><b>{d}</b> <code>{tag}</code> — {esc(txt)}</div>")
    if not NOTES:
        H.append("<div class=sub>无</div>")

    H.append("</body></html>")
    out = ROOT / "monitor.html"
    out.write_text("\n".join(H))
    print(f"[monitor] -> {out} ({len(rounds)} rounds, verify {'ALL PASS' if all_pass else 'FAIL'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
