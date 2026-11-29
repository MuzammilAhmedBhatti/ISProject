"""Forensic report writer: machine-readable JSON + a self-contained HTML page."""

from __future__ import annotations

import html
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__
from .scanner import ScanResult

_COLORS = {"STEGO": "#c0392b", "SUSPICIOUS": "#d68910", "CLEAN": "#1e8449", "ERROR": "#7f8c8d"}


def summarise(results: list[ScanResult]) -> dict:
    counts = {}
    for r in results:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1
    return {"total": len(results), **counts,
            "mean_scan_ms": round(sum(r.scan_ms for r in results) / max(1, len(results)), 1)}


def write_report(results: list[ScanResult], out_dir: str | Path, scanned: str,
                 threshold: float, quarantine_manifest: list[dict] | None = None) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {
        "tool": f"StegoSentinel StegoScan {__version__}",
        "generated_utc": stamp,
        "host": platform.node(),
        "scanned_path": str(scanned),
        "threshold": threshold,
        "summary": summarise(results),
    }
    ordered = sorted(results, key=lambda r: r.score, reverse=True)
    payload = {**meta, "results": [r.to_dict() for r in ordered],
               "quarantine": quarantine_manifest or []}
    jpath = out_dir / f"stegoscan_report_{stamp}.json"
    jpath.write_text(json.dumps(payload, indent=2))

    rows = []
    for r in ordered:
        c = _COLORS.get(r.verdict, "#000")
        why = "<br>".join(html.escape(x) for x in r.reasons) or ("&mdash;" if not r.error
                                                                  else html.escape(r.error))
        expl = ", ".join(f"{html.escape(e['description'])} ({e['contribution']:+.2f})"
                         for e in r.explanation[:3]) if r.decision_basis == "ml+rs" else "<i>ML not used</i>"
        rate = "" if r.estimated_rate is None else f"{r.estimated_rate:.3f}"
        size = "" if r.estimated_payload_bytes is None else f"{r.estimated_payload_bytes:,}"
        rows.append(
            f"<tr><td><b style='color:{c}'>{r.verdict}</b></td><td>{r.score:.3f}</td>"
            f"<td class=p>{html.escape(r.path)}</td><td>{r.width}&times;{r.height}&times;{r.channels}</td>"
            f"<td>{'' if r.ml_probability is None else f'{r.ml_probability:.3f}'}"
            f"{'' if r.decision_basis == 'ml+rs' else ' <i>(not used)</i>'}</td>"
            f"<td>{html.escape(r.decision_basis)}</td>"
            f"<td>{r.chi_square_p:.3f}</td><td>{r.rs_rate:.3f}</td><td>{rate}</td><td>{size}</td>"
            f"<td class=s>{why}</td><td class=s>{expl}</td>"
            f"<td class=h>{r.sha256[:16]}&hellip;</td></tr>")
    s = meta["summary"]
    q = ""
    if quarantine_manifest:
        q = "<h2>Quarantine</h2><ul>" + "".join(
            f"<li>{html.escape(m['original'])} &rarr; {html.escape(m['quarantined'])} "
            f"({m['action']}, integrity {'OK' if m['integrity_ok'] else 'MISMATCH'})</li>"
            for m in quarantine_manifest) + "</ul>"
    page = f"""<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>StegoScan Report</title><style>
body{{font:14px system-ui,sans-serif;margin:24px;color:#222;background:#fff}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:6px;text-align:left;vertical-align:top}}
th{{background:#f4f4f4}}.p{{word-break:break-all;max-width:260px}}.s{{font-size:12px;max-width:280px}}.h{{font-family:monospace;font-size:11px}}
.k{{display:inline-block;margin-right:18px;padding:8px 12px;background:#f4f4f4;border-radius:6px}}
</style></head><body>
<h1>StegoScan forensic report</h1>
<p>{html.escape(meta['tool'])} &middot; generated {stamp} (UTC) &middot; scanned <code>{html.escape(str(scanned))}</code>
&middot; threshold {threshold:.2f}</p>
<p><span class=k>Total <b>{s['total']}</b></span><span class=k style="color:{_COLORS['STEGO']}">Stego <b>{s.get('STEGO', 0)}</b></span>
<span class=k style="color:{_COLORS['SUSPICIOUS']}">Suspicious <b>{s.get('SUSPICIOUS', 0)}</b></span>
<span class=k style="color:{_COLORS['CLEAN']}">Clean <b>{s.get('CLEAN', 0)}</b></span>
<span class=k>Errors <b>{s.get('ERROR', 0)}</b></span><span class=k>Mean scan time <b>{s['mean_scan_ms']} ms</b></span></p>
<table><tr><th>Verdict</th><th>Score</th><th>File</th><th>Size</th><th>ML p</th><th>Basis</th><th>&chi;&sup2; p</th>
<th>RS rate</th><th>Est. rate (bpp)</th><th>Est. payload (B)</th><th>Why</th><th>Top ML evidence</th><th>SHA-256</th></tr>
{''.join(rows)}</table>{q}
<p style="color:#777;font-size:12px">Basis <i>rs-only (out of domain)</i>: the ML model was trained on
grayscale photos and is unreliable on colour images, so the verdict comes from RS analysis, which detects
LSB replacement but not LSB matching.<br>Scores are probabilities from a statistical detector, not proof. Verify
flagged files with extraction attempts or manual analysis before acting on them.</p>
</body></html>"""
    hpath = out_dir / f"stegoscan_report_{stamp}.html"
    hpath.write_text(page)
    return {"json": jpath, "html": hpath}
