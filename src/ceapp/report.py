"""Post-lecture research report (self-contained HTML, inline SVG, works offline).

Built only from the stored class-level tables (already suppressed). No images of the
classroom, no individual data. Charts follow the project's validated categorical
palette; every colour carries a text label as well, and each chart has a table view.
"""

from __future__ import annotations

import html
import json
import time
from typing import Dict, List, Optional, Sequence, Tuple

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PHASE_COLORS = {"lecture": PALETTE[0], "individual_work": PALETTE[1], "discussion": PALETTE[2],
                "qa": PALETTE[3], "transition": "#9c9c9c"}
PHASE_ABBR = {"lecture": "Lec", "individual_work": "Ind", "discussion": "Disc", "qa": "Q&A", "transition": "Tr"}
ACT_PHASE = {"board_teaching": "lecture", "presentation": "lecture", "questioning": "qa",
             "group_discussion": "discussion", "independent_problem_solving": "individual_work",
             "transition": "transition"}
ACT_ABBR = {"board_teaching": "Board", "presentation": "Slides", "questioning": "Quest", "group_discussion": "Group",
            "independent_problem_solving": "Solve", "transition": "Tr"}

W, PAD_L, PAD_R = 760, 52, 16


def _esc(x) -> str:
    return html.escape(str(x))


def _x(v, lo, hi, w=W):
    return PAD_L + (v - lo) / max(hi - lo, 1e-9) * (w - PAD_L - PAD_R)


def line_chart(series: List[Tuple[str, str, Sequence[Tuple[float, Optional[float]]]]], x_lo, x_hi, y_lo, y_hi,
               height=200, x_label="Minute of lesson", y_label="", bands=None, title="") -> str:
    """series: (name, colour, [(x, y or None)]). bands: [(x0, x1, colour, label)] drawn as a strip above."""
    strip = 22 if bands else 0
    H = height + strip + 34
    y0, y1 = strip + 8, strip + 8 + height
    sy = lambda v: y1 - (v - y_lo) / max(y_hi - y_lo, 1e-9) * (y1 - y0)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{_esc(title)}" '
           f'style="max-width:{W}px;font:11px system-ui,sans-serif">']
    for x0, x1, col, lab in bands or []:
        a, b = _x(x0, x_lo, x_hi), _x(x1, x_lo, x_hi)
        out.append(f'<rect x="{a:.1f}" y="2" width="{max(b - a - 2, 1):.1f}" height="16" rx="3" fill="{col}">'
                   f'<title>{_esc(lab)} {x0:g}-{x1:g}</title></rect>')
        if b - a > 26:
            out.append(f'<text x="{(a + b) / 2:.1f}" y="14" text-anchor="middle" fill="#191919">{_esc(lab)}</text>')
    for k in range(5):
        v = y_lo + k * (y_hi - y_lo) / 4
        out.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="#e6e6e6"/>')
        out.append(f'<text x="{PAD_L - 6}" y="{sy(v) + 4:.1f}" text-anchor="end" fill="#666">{v:g}</text>')
    for k in range(7):
        v = x_lo + k * (x_hi - x_lo) / 6
        out.append(f'<text x="{_x(v, x_lo, x_hi):.1f}" y="{y1 + 14}" text-anchor="middle" fill="#666">{v:.0f}</text>')
    out.append(f'<text x="{(PAD_L + W - PAD_R) / 2}" y="{H - 4}" text-anchor="middle" fill="#666">{_esc(x_label)}</text>')
    out.append(f'<text x="12" y="{(y0 + y1) / 2}" transform="rotate(-90 12 {(y0 + y1) / 2})" text-anchor="middle" '
               f'fill="#666">{_esc(y_label)}</text>')
    for name, col, pts in series:
        segs, cur = [], []
        for x, y in pts:
            if y is None:
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append(f"{_x(x, x_lo, x_hi):.1f},{sy(min(max(y, y_lo), y_hi)):.1f}")
        if cur:
            segs.append(cur)
        for sgm in segs:
            out.append(f'<polyline points="{" ".join(sgm)}" fill="none" stroke="{col}" stroke-width="2" '
                       f'stroke-linejoin="round"><title>{_esc(name)}</title></polyline>')
    out.append("</svg>")
    legend = " ".join(f'<span style="display:inline-flex;align-items:center;margin-right:14px">'
                      f'<span style="width:14px;height:3px;background:{c};display:inline-block;margin-right:5px"></span>'
                      f'{_esc(n)}</span>' for n, c, _ in series)
    return f'<figure><figcaption><b>{_esc(title)}</b></figcaption>{"".join(out)}<div class="legend">{legend}</div></figure>'


def curve_chart(rows: List[Dict], title: str, unit: str) -> str:
    """Event-aligned mean curve with its 95% band."""
    if not rows:
        return ""
    xs = [r["offset_s"] for r in rows]
    lo = min(min(r["ci_low"] for r in rows), 0)
    hi = max(max(r["ci_high"] for r in rows), 0)
    pad = max((hi - lo) * 0.1, 1)
    lo, hi = lo - pad, hi + pad
    x_lo, x_hi = min(xs), max(xs) + 5
    H, y0, y1 = 210, 10, 180
    sy = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
    band = " ".join(f"{_x(r['offset_s'] + 2.5, x_lo, x_hi):.1f},{sy(r['ci_high']):.1f}" for r in rows) + " " + \
        " ".join(f"{_x(r['offset_s'] + 2.5, x_lo, x_hi):.1f},{sy(r['ci_low']):.1f}" for r in reversed(rows))
    line = " ".join(f"{_x(r['offset_s'] + 2.5, x_lo, x_hi):.1f},{sy(r['mean']):.1f}" for r in rows)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{_esc(title)}" '
           f'style="max-width:{W}px;font:11px system-ui,sans-serif">',
           f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{sy(0):.1f}" y2="{sy(0):.1f}" stroke="#9c9c9c"/>',
           f'<line x1="{_x(0, x_lo, x_hi):.1f}" x2="{_x(0, x_lo, x_hi):.1f}" y1="{y0}" y2="{y1}" stroke="#191919" '
           f'stroke-dasharray="3 3"/>',
           f'<text x="{_x(0, x_lo, x_hi) + 4:.1f}" y="{y0 + 10}" fill="#191919">event</text>',
           f'<polygon points="{band}" fill="{PALETTE[0]}" opacity="0.18"><title>95% interval</title></polygon>',
           f'<polyline points="{line}" fill="none" stroke="{PALETTE[0]}" stroke-width="2"/>']
    for k in range(5):
        v = lo + k * (hi - lo) / 4
        out.append(f'<text x="{PAD_L - 6}" y="{sy(v) + 4:.1f}" text-anchor="end" fill="#666">{v:.1f}</text>')
    for v in range(int(x_lo), int(x_hi) + 1, 30):
        out.append(f'<text x="{_x(v, x_lo, x_hi):.1f}" y="{y1 + 14}" text-anchor="middle" fill="#666">{v}</text>')
    out.append(f'<text x="{(PAD_L + W - PAD_R) / 2}" y="{H - 2}" text-anchor="middle" fill="#666">seconds from event; '
               f'change from the 30 s before ({_esc(unit)})</text></svg>')
    return f'<figure><figcaption><b>{_esc(title)}</b></figcaption>{"".join(out)}</figure>'


def table(rows: List[Dict], cols: List[Tuple[str, str]], fmt=None) -> str:
    fmt = fmt or {}
    head = "".join(f"<th scope='col'>{_esc(h)}</th>" for _, h in cols)
    body = []
    for r in rows:
        cells = []
        for k, _ in cols:
            v = r.get(k)
            cells.append(f"<td>{_esc(fmt[k](v) if k in fmt and v is not None else ('-' if v is None else v))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


CSS = """
body{font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;color:#191919;max-width:820px;margin:24px auto;padding:0 16px}
h1{font-size:22px;margin-bottom:4px}h2{font-size:17px;margin-top:28px;border-bottom:1px solid #e6e6e6;padding-bottom:4px}
.banner{border-left:4px solid #f2a600;background:#fff8e6;padding:8px 12px;margin:12px 0}
.note{color:#555;font-size:13px}table{border-collapse:collapse;width:100%;font-size:12.5px;margin:8px 0}
th,td{border-bottom:1px solid #eee;padding:4px 6px;text-align:left}th{background:#fafafa}
figure{margin:12px 0}figcaption{margin-bottom:4px}.legend{font-size:12px;color:#444;margin-top:2px}
"""


def build_report(con, sid: int, k: int) -> str:
    q = lambda sql, *a: [dict(zip([d[0] for d in cur.description], row))
                         for cur in [con.execute(sql, a)] for row in cur.fetchall()]
    s = q("SELECT * FROM sessions WHERE id=?", sid)
    if not s:
        raise ValueError(f"no session {sid}")
    s = s[0]
    mins = q("SELECT * FROM minutes WHERE session_id=? ORDER BY minute", sid)
    simulated = (s.get("source_kind") == "simulated") or "simulated" in (s.get("label") or "").lower()
    segs = _safe(q, "SELECT * FROM activity_segments WHERE session_id=? ORDER BY start_s", sid)
    resp = _safe(q, "SELECT * FROM strategy_responses WHERE session_id=? ORDER BY event_type, zone, indicator", sid)
    curves = _safe(q, "SELECT * FROM response_curves WHERE session_id=? ORDER BY event_type, indicator, zone, offset_s", sid)
    comps = _safe(q, "SELECT * FROM activity_comparisons WHERE session_id=?", sid)
    n_min = len(mins)
    pub = [m for m in mins if not m.get("insufficient")]
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Lecture report: session {sid}</title>"
             f"<style>{CSS}</style></head><body>",
             f"<h1>Post-lecture research report</h1><div class='note'>Session {sid}: {_esc(s.get('label'))} &middot; "
             f"generated {time.strftime('%Y-%m-%d %H:%M')} by the local app &middot; {n_min} minutes, "
             f"{len(pub)} published (others hidden: fewer than {k} people measured)</div>"]
    if simulated:
        parts.append("<div class='banner'><b>SIMULATED DATA.</b> This report was made from the built-in simulator, "
                     "not a real classroom. Nothing in it is an empirical finding.</div>")
    parts.append("<div class='banner'>All numbers describe observable, class-level behaviour (head raised, head "
                 "lowered, orientation, movement, speech activity). They are <b>not</b> measures of attention, "
                 "engagement or learning, and associations in time are <b>not</b> evidence that a teaching activity "
                 "caused a change.</div>")
    # timeline
    lo, hi = 0, max(n_min, 1)
    bands = []
    if segs:
        bands = [(g["start_s"] / 60, g["end_s"] / 60, PHASE_COLORS[ACT_PHASE.get(g["activity"], "transition")],
                  ACT_ABBR.get(g["activity"], g["activity"])) for g in segs]
        src = segs[0]["source"]
    else:
        bands = [(m["minute"], m["minute"] + 1, PHASE_COLORS.get(m["phase_mm"] or "transition", "#9c9c9c"),
                  PHASE_ABBR.get(m["phase_mm"] or "transition", "")) for m in mins if m.get("phase_mm")]
        src = "inferred (multimodal)"
    ser = [("Head raised % (vision)", PALETTE[0], [(m["minute"] + 0.5, m.get("head_up_pct")) for m in mins])]
    if any(m.get("audio_class_pct") is not None for m in mins):
        ser.append(("Class speech % (audio)", PALETTE[1], [(m["minute"] + 0.5, m.get("audio_class_pct")) for m in mins]))
    if any(m.get("audio_instructor_pct") is not None for m in mins):
        ser.append(("Instructor speech % (audio)", PALETTE[2],
                    [(m["minute"] + 0.5, m.get("audio_instructor_pct")) for m in mins]))
    parts.append("<h2>Multimodal timeline</h2>")
    parts.append(line_chart(ser, lo, hi, 0, 100, y_label="% of minute / of students", bands=bands,
                            title=f"Teaching activity ({src}) with class-level indicators per minute"))
    dis = [m for m in mins if m.get("modality_conflict")]
    parts.append(f"<p class='note'>Activity strip source: {_esc(src)}. Gaps in lines = minutes hidden for privacy or "
                 f"without that modality. Vision and audio disagreed strongly in {len(dis)} minute(s)"
                 + (": " + ", ".join(str(m['minute']) for m in dis[:20]) if dis else "") + ".</p>")
    # responses
    parts.append("<h2>Responses after teaching events</h2>")
    if not resp:
        parts.append("<p>No event type had enough events in this lecture (or teacher consent is not set). "
                     "Pool lectures with <code>analyze_strategies.py</code>.</p>")
    else:
        parts.append(table(resp, [("event_type", "Event"), ("zone", "Zone"), ("indicator", "Indicator"),
                                  ("n_events", "Events"), ("delta", "Change"), ("ci_low", "95% low"),
                                  ("ci_high", "95% high"), ("latency_s", "Latency s"), ("magnitude", "Peak"),
                                  ("duration_s", "Duration s"), ("recovery_s", "Recovery s"),
                                  ("excess", "vs matched"), ("matched_p", "p (matched)")],
                           fmt={k: (lambda v: f"{v:+.1f}") for k in ("delta", "ci_low", "ci_high", "magnitude", "excess")}
                           | {"matched_p": lambda v: f"{v:.3f}"}))
        parts.append("<p class='note'>Change = mean in [5 s, 35 s) after the event minus the 30 s before, in "
                     "percentage points (movement: shoulder-widths/s). 95% interval respects clusters of overlapping "
                     "events. 'vs matched' compares with pseudo-events inside the same activity (context-matched "
                     "baseline). Latency, peak, duration and recovery are shown only when the change differs from that "
                     "baseline (p &lt; 0.05); '-' means no detectable response. Fewer than 8 events: treat as "
                     "descriptive and pool across lectures.</p>")
        shown = 0
        for et in sorted({r["event_type"] for r in resp}):
            rows = [c for c in curves if c["event_type"] == et and c["indicator"] == "head_up" and c["zone"] == "class"]
            if rows and shown < 6:
                parts.append(curve_chart(rows, f"Head raised % around '{et}' (class, n={rows[0]['n_events']})",
                                         "percentage points"))
                shown += 1
    if comps:
        parts.append("<h2>Comparisons between activities (published minutes)</h2>")
        parts.append(table(comps, [("indicator", "Indicator"), ("activity_a", "A"), ("activity_b", "B"),
                                   ("n_a", "min A"), ("n_b", "min B"), ("diff", "A - B"), ("ci_low", "95% low"),
                                   ("ci_high", "95% high")],
                           fmt={k: (lambda v: f"{v:+.1f}") for k in ("diff", "ci_low", "ci_high")}))
    # data quality
    parts.append("<h2>Data quality</h2>")
    dq = {"minutes": n_min, "published minutes": len(pub),
          "audio available (minutes)": sum(1 for m in mins if m.get("audio_available")),
          "camera outage (s)": round(sum(m.get("camera_dropout_s") or 0 for m in mins), 1),
          "median analysed fps": _median([m.get("fps") for m in mins])}
    parts.append(table([dq], [(k, k) for k in dq]))
    parts.append("<h2>Limitations</h2><ul><li>Pose and speech detectors make errors that are not included in the "
                 "intervals.</li><li>Inferred activities come from the same signals they are compared with; use "
                 "independent annotations for conclusions.</li><li>One lecture is one observation: compare teaching "
                 "strategies across many lectures (random-effects pooling) before drawing conclusions.</li></ul>")
    parts.append(f"<p class='note'>Settings: {_esc(json.dumps({'min_group_size': k}))}. Generated offline from "
                 "class-level tables; contains no images, audio or individual data.</p></body></html>")
    return "".join(parts)


def _safe(q, sql, *a):
    try:
        return q(sql, *a)
    except Exception:
        return []


def _median(v):
    v = sorted(x for x in v if x is not None)
    return v[len(v) // 2] if v else None
