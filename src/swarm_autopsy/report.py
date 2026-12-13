"""Self-contained interactive HTML report generator for Swarm Autopsy.

Left pane: verified/flagged findings list (filterable by verification status & category).
Right pane: jump-to-line chronological swarm log with highlighted cited evidence lines.
Top panel: KPI summary + embedded interactive SVG chart of task completion & swarm activity over ticks.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _build_activity_svg(viz: dict[str, Any] | None) -> str:
    if not viz or not viz.get("ticks"):
        return "<div class='empty-chart'>No tick activity trace attached.</div>"

    ticks = viz["ticks"]
    metrics = viz.get("metrics") or {}
    n_tasks = max(1, int(metrics.get("n_tasks") or max(t["done"] for t in ticks) or 1))
    max_active = max(1, max(int(t.get("active_count", 0)) for t in ticks))
    max_denied = max(1, max(int(t.get("denied_count", 0)) for t in ticks))

    w, h = 920, 180
    pad_l, pad_r, pad_t, pad_b = 44, 24, 18, 28
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    n = max(1, len(ticks) - 1)

    def x_pos(i: int) -> float:
        return pad_l + (cw * i / n)

    def y_done(v: int) -> float:
        return pad_t + ch * (1.0 - min(1.0, v / n_tasks))

    def y_active(v: int) -> float:
        return pad_t + ch * (1.0 - min(1.0, v / max_active))

    done_pts = " ".join(f"{x_pos(i):.1f},{y_done(int(t['done'])):.1f}" for i, t in enumerate(ticks))
    act_pts = " ".join(f"{x_pos(i):.1f},{y_active(int(t.get('active_count', 0))):.1f}" for i, t in enumerate(ticks))

    crash_markers: list[str] = []
    reclaim_markers: list[str] = []
    denied_bars: list[str] = []
    bar_w = max(2.0, cw / max(1, len(ticks)) * 0.55)
    for i, t in enumerate(ticks):
        xp = x_pos(i)
        dc = int(t.get("denied_count", 0))
        if dc > 0:
            bh = ch * 0.45 * (dc / max_denied)
            denied_bars.append(
                f"<rect x='{xp - bar_w / 2:.1f}' y='{pad_t + ch - bh:.1f}' width='{bar_w:.1f}' height='{bh:.1f}' "
                f"fill='#f59e0b' opacity='0.35'><title>T{t['t']:02d}: {dc} denied</title></rect>"
            )
        if int(t.get("crashes", 0)) > 0:
            crash_markers.append(
                f"<circle cx='{xp:.1f}' cy='{pad_t + 8}' r='4' fill='#ef4444'>"
                f"<title>T{t['t']:02d}: {t['crashes']} crash(es)</title></circle>"
            )
        if int(t.get("reclaims", 0)) > 0:
            reclaim_markers.append(
                f"<circle cx='{xp:.1f}' cy='{pad_t + 20}' r='3.5' fill='#a855f7'>"
                f"<title>T{t['t']:02d}: {t['reclaims']} reclaim(s)</title></circle>"
            )

    grid_lines = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yp = pad_t + ch * frac
        lbl = int(round((1.0 - frac) * 100))
        grid_lines.append(
            f"<line x1='{pad_l}' y1='{yp:.1f}' x2='{w - pad_r}' y2='{yp:.1f}' stroke='#1e293b' stroke-dasharray='3,3'/>"
            f"<text x='{pad_l - 8}' y='{yp + 4:.1f}' text-anchor='end' fill='#64748b' font-size='10'>{lbl}%</text>"
        )

    return f"""
<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Swarm activity over ticks">
  {''.join(grid_lines)}
  {''.join(denied_bars)}
  <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="{act_pts}" opacity="0.85"/>
  <polyline fill="none" stroke="#10b981" stroke-width="2.5" points="{done_pts}"/>
  {''.join(crash_markers)}
  {''.join(reclaim_markers)}
  <text x="{pad_l}" y="{h - 6}" fill="#94a3b8" font-size="11">T00</text>
  <text x="{w - pad_r}" y="{h - 6}" text-anchor="end" fill="#94a3b8" font-size="11">T{ticks[-1]['t']:02d}</text>
</svg>
<div class="chart-legend">
  <span><i style="background:#10b981"></i>DAG Done (%)</span>
  <span><i style="background:#38bdf8"></i>Active Agents (rel.)</span>
  <span><i style="background:#f59e0b"></i>Denied Actions</span>
  <span><i style="background:#ef4444"></i>Crashes</span>
  <span><i style="background:#a855f7"></i>Task Reclaims</span>
</div>
"""


def generate_html_report(
    verified_report: dict[str, Any],
    log_text: str,
    *,
    viz_trace: dict[str, Any] | None = None,
    eval_report: dict[str, Any] | None = None,
    pack_stats: dict[str, Any] | None = None,
) -> str:
    """Build a single self-contained HTML autopsy dashboard."""
    lines = log_text.splitlines()
    ver_sum = verified_report.get("verification_summary") or {}
    usage = verified_report.get("usage") or {}
    metrics = (viz_trace or {}).get("metrics") or {}

    n_agents = metrics.get("N") or (pack_stats or {}).get("n_agents") or "?"
    n_ticks = metrics.get("ticks") or (pack_stats or {}).get("ticks") or "?"
    est_toks = usage.get("prompt_tokens") or (pack_stats or {}).get("estimated_tokens") or 0
    tok_label = f"{est_toks / 1_000_000:.2f}M" if est_toks >= 1_000_000 else f"{est_toks / 1_000:.1f}K"

    planted_str = "N/A"
    if eval_report and eval_report.get("planted_faults"):
        pf = eval_report["planted_faults"]
        planted_str = f"{pf['found']}/{pf['total']} ({pf['recall_pct']}%)"

    # Keep HTML fast even for 60,000-line logs by embedding log lines as JSON array and rendering on demand around jump targets
    payload_json = json.dumps(
        {
            "findings": verified_report.get("findings") or [],
            "lines": lines,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    chart_html = _build_activity_svg(viz_trace)
    exec_summary = html.escape(str(verified_report.get("executive_summary") or "No executive summary."))
    model_name = html.escape(str(verified_report.get("model") or "subq-savant-1.4"))
    mode_name = html.escape(str(verified_report.get("mode") or "full_context"))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Swarm Autopsy Report</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --border: #1f2937; --text: #e2e8f0;
    --muted: #94a3b8; --accent: #38bdf8; --ok: #10b981; --warn: #f59e0b; --bad: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ padding: 18px 24px; border-bottom: 1px solid var(--border); background: #0f172a; }}
  header h1 {{ margin: 0 0 6px; font-size: 20px; display: flex; align-items: center; gap: 10px; }}
  .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #1e293b; color: var(--accent); font-weight: 600; }}
  .summary-text {{ margin: 6px 0 0; color: var(--muted); font-size: 13px; line-height: 1.5; max-width: 1100px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; padding: 14px 24px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .chart-wrap {{ margin: 0 24px 14px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; }}
  .chart-svg {{ width: 100%; height: 170px; display: block; }}
  .chart-legend {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .chart-legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  .workspace {{ display: grid; grid-template-columns: 440px 1fr; gap: 14px; padding: 0 24px 24px; height: calc(100vh - 340px); min-height: 460px; }}
  .pane {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; display: flex; flex-direction: column; overflow: hidden; }}
  .pane-hdr {{ padding: 10px 14px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 8px; background: #0f172a; }}
  .pane-hdr h2 {{ margin: 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .filters {{ display: flex; gap: 6px; }}
  .filters button {{ background: #1e293b; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; font-size: 11px; cursor: pointer; }}
  .filters button.active {{ background: var(--accent); color: #0b1120; border-color: var(--accent); font-weight: 600; }}
  .findings-list {{ overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 8px; }}
  .card {{ border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; cursor: pointer; background: #0f172a; transition: border-color .15s; }}
  .card:hover, .card.selected {{ border-color: var(--accent); }}
  .card-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 4px; }}
  .pill {{ font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 999px; text-transform: uppercase; }}
  .pill.verified {{ background: rgba(16,185,129,.18); color: #34d399; }}
  .pill.partial {{ background: rgba(245,158,11,.18); color: #fbbf24; }}
  .pill.hallucinated {{ background: rgba(239,68,68,.18); color: #f87171; }}
  .cat {{ font-size: 11px; color: var(--accent); font-family: ui-monospace, monospace; }}
  .card h3 {{ margin: 4px 0; font-size: 13px; }}
  .card p {{ margin: 4px 0; font-size: 12px; color: var(--muted); line-height: 1.45; }}
  .meta-row {{ font-size: 11px; color: #cbd5e1; font-family: ui-monospace, monospace; margin-top: 6px; }}
  .checks {{ margin-top: 6px; font-size: 11px; font-family: ui-monospace, monospace; color: var(--muted); }}
  .checks .ok {{ color: #34d399; }} .checks .fail {{ color: #f87171; }}
  .log-controls {{ display: flex; gap: 8px; align-items: center; }}
  .log-controls input {{ background: #1e293b; border: 1px solid var(--border); color: var(--text); border-radius: 6px; padding: 4px 8px; font-size: 12px; width: 170px; }}
  .log-view {{ flex: 1; overflow: auto; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; line-height: 1.5; padding: 10px 12px; background: #070b14; }}
  .log-line {{ white-space: pre; padding: 1px 6px; border-radius: 4px; }}
  .log-line.cited {{ background: rgba(56, 189, 248, 0.22); border-left: 3px solid var(--accent); color: #f8fafc; }}
  .log-line.ctx {{ color: #94a3b8; }}
  .jump-bar {{ padding: 8px 12px; border-bottom: 1px solid var(--border); font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .jump-chip {{ background: #1e293b; color: var(--accent); border: 1px solid #334155; border-radius: 5px; padding: 2px 7px; font-family: ui-monospace, monospace; font-size: 11px; cursor: pointer; }}
  .jump-chip:hover {{ background: #334155; }}
</style>
</head>
<body>
<header>
  <h1>Swarm Autopsy <span class="badge">{model_name}</span> <span class="badge">{mode_name}</span></h1>
  <p class="summary-text">{exec_summary}</p>
</header>

<section class="kpis">
  <div class="kpi"><div class="lbl">Swarm Size</div><div class="val">{n_agents} agents</div></div>
  <div class="kpi"><div class="lbl">Episode Ticks</div><div class="val">{n_ticks}</div></div>
  <div class="kpi"><div class="lbl">Log Context</div><div class="val">{tok_label} tok</div></div>
  <div class="kpi"><div class="lbl">Verified Findings</div><div class="val" style="color:var(--ok)">{ver_sum.get('verified', 0)} / {ver_sum.get('total_findings', 0)}</div></div>
  <div class="kpi"><div class="lbl">Hallucinated</div><div class="val" style="color:var(--bad)">{ver_sum.get('hallucinated', 0)}</div></div>
  <div class="kpi"><div class="lbl">Planted Fault Recall</div><div class="val" style="color:var(--accent)">{planted_str}</div></div>
</section>

<section class="chart-wrap">{chart_html}</section>

<main class="workspace">
  <section class="pane">
    <div class="pane-hdr">
      <h2>Findings</h2>
      <div class="filters" id="filterBar">
        <button data-f="all" class="active">All</button>
        <button data-f="verified">Verified</button>
        <button data-f="partial">Partial</button>
        <button data-f="hallucinated">Flagged</button>
      </div>
    </div>
    <div class="findings-list" id="findingsList"></div>
  </section>

  <section class="pane">
    <div class="pane-hdr">
      <h2>Chronological Log ({len(lines):,} lines)</h2>
      <div class="log-controls">
        <input id="lineSearch" placeholder="Jump L# or search agent..." />
      </div>
    </div>
    <div class="jump-bar" id="jumpBar">Select a finding on the left to inspect its cited evidence lines.</div>
    <div class="log-view" id="logView"></div>
  </section>
</main>

<script>
const DATA = {payload_json};
let activeFilter = 'all';
let selectedId = null;

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function renderLogWindow(centerLine, citedSet) {{
  const total = DATA.lines.length;
  const radius = 35;
  const lo = Math.max(1, centerLine - radius);
  const hi = Math.min(total, centerLine + radius);
  const out = [];
  if (lo > 1) out.push(`<div class="log-line ctx">... (${{lo - 1}} earlier lines hidden; use jump chips or search) ...</div>`);
  for (let ln = lo; ln <= hi; ln++) {{
    const cls = citedSet.has(ln) ? 'log-line cited' : 'log-line ctx';
    out.push(`<div class="${{cls}}" id="ln-${{ln}}">${{esc(DATA.lines[ln - 1])}}</div>`);
  }}
  if (hi < total) out.push(`<div class="log-line ctx">... (${{total - hi}} later lines hidden) ...</div>`);
  const view = document.getElementById('logView');
  view.innerHTML = out.join('');
  const el = document.getElementById('ln-' + centerLine);
  if (el) el.scrollIntoView({{ block: 'center' }});
}}

function selectFinding(f) {{
  selectedId = f.id;
  renderFindings();
  const cited = (f.evidence_lines || []).filter(n => n >= 1 && n <= DATA.lines.length);
  const citedSet = new Set(cited);
  const bar = document.getElementById('jumpBar');
  if (!cited.length) {{
    bar.innerHTML = 'No valid in-bounds lines cited for this finding.';
    renderLogWindow(1, citedSet);
    return;
  }}
  bar.innerHTML = `<strong>${{esc(f.id)}}</strong> cited lines: ` + cited.map(ln =>
    `<button class="jump-chip" onclick="jumpLine(${{ln}})">L${{String(ln).padStart(6,'0')}}</button>`
  ).join('');
  window._citedSet = citedSet;
  renderLogWindow(cited[0], citedSet);
}}

window.jumpLine = function(ln) {{
  renderLogWindow(ln, window._citedSet || new Set([ln]));
}};

function renderFindings() {{
  const box = document.getElementById('findingsList');
  const items = DATA.findings.filter(f => activeFilter === 'all' || (f.verification && f.verification.status === activeFilter));
  if (!items.length) {{
    box.innerHTML = '<div style="padding:16px;color:#94a3b8;font-size:13px">No findings match this filter.</div>';
    return;
  }}
  box.innerHTML = items.map(f => {{
    const v = f.verification || {{ status: 'partial', score: 0, checks_passed: [], checks_failed: [] }};
    const sel = f.id === selectedId ? ' selected' : '';
    const okTxt = (v.checks_passed || []).slice(0, 3).map(c => `<span class="ok">✓ ${{esc(c)}}</span>`).join(' · ');
    const failTxt = (v.checks_failed || []).slice(0, 3).map(c => `<span class="fail">✗ ${{esc(c)}}</span>`).join(' · ');
    return `<div class="card${{sel}}" data-id="${{esc(f.id)}}">
      <div class="card-top">
        <span class="cat">${{esc(f.id)}} · ${{esc(f.category)}} · T${{f.tick_start}}-T${{f.tick_end}}</span>
        <span class="pill ${{esc(v.status)}}">${{esc(v.status)}} (${{v.score}})</span>
      </div>
      <h3>${{esc(f.title)}}</h3>
      <p>${{esc(f.explanation)}}</p>
      <div class="meta-row">Agents: ${{esc((f.agents||[]).join(', '))}} ${{f.tasks && f.tasks.length ? '| Tasks: ' + esc(f.tasks.join(', ')) : ''}}</div>
      <div class="checks">${{okTxt}} ${{failTxt ? '<br/>' + failTxt : ''}}</div>
    </div>`;
  }}).join('');
  box.querySelectorAll('.card').forEach(el => {{
    el.addEventListener('click', () => {{
      const f = DATA.findings.find(x => x.id === el.dataset.id);
      if (f) selectFinding(f);
    }});
  }});
}}

document.querySelectorAll('#filterBar button').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#filterBar button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    activeFilter = btn.dataset.f;
    renderFindings();
  }});
}});

document.getElementById('lineSearch').addEventListener('keydown', e => {{
  if (e.key !== 'Enter') return;
  const q = e.target.value.trim();
  if (!q) return;
  const m = q.match(/^L?(\\d+)$/i);
  if (m) {{
    const ln = parseInt(m[1], 10);
    renderLogWindow(Math.min(Math.max(1, ln), DATA.lines.length), new Set([ln]));
    return;
  }}
  const low = q.toLowerCase();
  const idx = DATA.lines.findIndex(line => line.toLowerCase().includes(low));
  if (idx >= 0) {{
    renderLogWindow(idx + 1, new Set([idx + 1]));
  }}
}});

renderFindings();
if (DATA.findings.length) selectFinding(DATA.findings[0]);
else renderLogWindow(1, new Set());
</script>
</body>
</html>
"""


def write_html_report(
    out_path: Path,
    verified_report: dict[str, Any],
    log_text: str,
    *,
    viz_trace: dict[str, Any] | None = None,
    eval_report: dict[str, Any] | None = None,
    pack_stats: dict[str, Any] | None = None,
) -> Path:
    html_str = generate_html_report(
        verified_report,
        log_text,
        viz_trace=viz_trace,
        eval_report=eval_report,
        pack_stats=pack_stats,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_str, encoding="utf-8")
    return out_path
