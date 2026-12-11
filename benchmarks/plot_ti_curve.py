#!/usr/bin/env python3
"""Generate publication-quality Throughput-Interactivity Pareto curves (SVG + PNG)
from llama-benchy Markdown output tables:
  1. throughput_interactivity_gb10.{svg,png} — Tortoise standalone (cold 1K vs cached 32K)
  2. tortoise_vs_sglang_gb10.{svg,png}       — 2-panel Tortoise vs SGLang comparison
"""

import re
import subprocess
import sys
from pathlib import Path


def parse_benchy_md(path: Path, tg_prefix: str, pp_prefix: str):
    """Parse llama-benchy markdown table for tg and pp rows keyed by concurrency."""
    tg_rows = {}
    pp_rows = {}
    for line in path.read_text().splitlines():
        if not line.startswith("|") or line.startswith("|:"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 9 or cols[0] == "model":
            continue
        test = cols[1]
        m_c = re.search(r"\(c(\d+)\)", test)
        if not m_c:
            continue
        conc = int(m_c.group(1))

        def first_float(s: str):
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)", s)
            return float(m.group(1)) if m else None

        if test.startswith(tg_prefix):
            tg_rows[conc] = {
                "conc": conc,
                "total_tps": first_float(cols[2]),
                "req_tps": first_float(cols[3]),
                "peak_tps": first_float(cols[4]),
                "peak_req_tps": first_float(cols[5]),
            }
        elif test.startswith(pp_prefix):
            pp_rows[conc] = {
                "conc": conc,
                "ttft_ms": first_float(cols[6]),
                "pp_tps": first_float(cols[2]),
            }

    points = []
    for c in sorted(tg_rows.keys()):
        row = dict(tg_rows[c])
        if c in pp_rows:
            row["ttft_ms"] = pp_rows[c]["ttft_ms"]
            row["pp_tps"] = pp_rows[c]["pp_tps"]
        points.append(row)
    return points


def render_png(svg: str, png_path: Path, width: int, height: int):
    html_path = Path(f"/tmp/{png_path.stem}_render.html")
    html_path.write_text(
        f'<!doctype html><html><head><style>html,body{{margin:0;padding:0;overflow:hidden;background:#fff;}}</style></head><body>{svg}</body></html>'
    )
    try:
        subprocess.run(
            [
                "google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                f"--screenshot={png_path}",
                f"--window-size={width},{height}",
                "--force-device-scale-factor=2",
                f"file://{html_path}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"Wrote {png_path}")
    except Exception as e:
        print(f"Warning: could not render PNG via google-chrome: {e}", file=sys.stderr)


def build_tortoise_svg(cold_pts, cached_pts) -> str:
    W, H = 980, 580
    ml, mr, mt, mb = 82, 42, 86, 78
    pw = W - ml - mr
    ph = H - mt - mb

    x_min, x_max = 0.0, 76.0
    y_min, y_max = 0.0, 180.0

    def sx(x):
        return ml + (x - x_min) / (x_max - x_min) * pw

    def sy(y):
        return mt + ph - (y - y_min) / (y_max - y_min) * ph

    c_cold = "#2563eb"
    c_cold_peak = "#93c5fd"
    c_cached = "#059669"
    c_cached_peak = "#6ee7b7"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>"
        "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }"
        ".title { font-size: 20px; font-weight: 700; fill: #111827; }"
        ".subtitle { font-size: 12.5px; fill: #4b5563; }"
        ".axis-label { font-size: 13px; font-weight: 600; fill: #1f2937; }"
        ".tick { font-size: 11.5px; fill: #4b5563; }"
        ".pt-label { font-size: 10.8px; font-weight: 700; paint-order: stroke; stroke: #fafbfc; stroke-width: 4px; stroke-linejoin: round; }"
        ".pt-sub { font-size: 9.6px; fill: #4b5563; paint-order: stroke; stroke: #fafbfc; stroke-width: 3.5px; stroke-linejoin: round; }"
        ".peak-tag { font-size: 9.8px; font-weight: 600; paint-order: stroke; stroke: #fafbfc; stroke-width: 3.5px; }"
        ".legend { font-size: 11.8px; fill: #1f2937; }"
        ".note { font-size: 10.5px; fill: #6b7280; }"
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#fafbfc" stroke="#d1d5db" stroke-width="1"/>',
        f'<text x="{ml}" y="34" class="title">Tortoise (qwen4-engine) — Throughput–Interactivity Curve</text>',
        f'<text x="{ml}" y="54" class="subtitle">'
        "v0.1.1 · NVIDIA DGX Spark (GB10, 273 GB/s LPDDR5X) · Qwen4-35B-A3B-NVFP4 · llama-benchy (B = 1, 2, 3, 4, 6, 8 · temp=0 · exact-tg=256)"
        "</text>",
    ]

    for x in range(0, 80, 10):
        px = sx(x)
        lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="#e5e9f0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="tick">{x}</text>')

    for y in range(0, 181, 20):
        py = sy(y)
        lines.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#e5e9f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 10}" y="{py + 4:.1f}" text-anchor="end" class="tick">{y}</text>')

    lines.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#4c566a" stroke-width="1.3"/>')
    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#4c566a" stroke-width="1.3"/>')
    lines.append(
        f'<text x="{ml + pw / 2:.1f}" y="{H - 28}" text-anchor="middle" class="axis-label">'
        "Interactivity — Per-Agent Decode Speed (tok/s/user)  →  Faster single agent</text>"
    )
    lines.append(
        f'<text x="24" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 24 {mt + ph / 2:.1f})">Total Decode Throughput (tok/s)</text>'
    )

    def polyline(pts, x_key, y_key, color, width, dash=""):
        coords = " ".join(f"{sx(p[x_key]):.1f},{sy(p[y_key]):.1f}" for p in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{dash_attr} stroke-linejoin="round" stroke-linecap="round" points="{coords}"/>')

    polyline(cold_pts, "peak_req_tps", "peak_tps", c_cold_peak, 2.0, "6,4")
    polyline(cached_pts, "peak_req_tps", "peak_tps", c_cached_peak, 2.0, "6,4")
    polyline(cold_pts, "req_tps", "total_tps", c_cold, 3.0)
    polyline(cached_pts, "req_tps", "total_tps", c_cached, 3.0)

    for p in cold_pts:
        lines.append(f'<circle cx="{sx(p["peak_req_tps"]):.1f}" cy="{sy(p["peak_tps"]):.1f}" r="3.5" fill="#ffffff" stroke="{c_cold}" stroke-width="1.5"/>')
    for p in cached_pts:
        lines.append(f'<circle cx="{sx(p["peak_req_tps"]):.1f}" cy="{sy(p["peak_tps"]):.1f}" r="3.5" fill="#ffffff" stroke="{c_cached}" stroke-width="1.5"/>')

    cold_offsets = {1: (-2, -26, "end"), 2: (0, -24, "start"), 3: (-6, 18, "end"), 4: (-8, 18, "end"), 6: (6, -24, "start"), 8: (-10, -10, "end")}
    cached_offsets = {1: (0, 22, "middle"), 2: (10, 22, "start"), 3: (2, 24, "middle"), 4: (-4, 22, "middle"), 6: (-4, 22, "middle"), 8: (-10, -6, "end")}

    for p in cold_pts:
        px, py = sx(p["req_tps"]), sy(p["total_tps"])
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{c_cold}" stroke="#ffffff" stroke-width="1.8"/>')
        dx, dy, anchor = cold_offsets[p["conc"]]
        lines.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="pt-label" fill="{c_cold}">B={p["conc"]} ({p["req_tps"]:.1f} / {p["total_tps"]:.0f})</text>')
        lines.append(f'<text x="{px + dx:.1f}" y="{py + dy + 12:.1f}" text-anchor="{anchor}" class="pt-sub">TTFT {p["ttft_ms"]/1000:.2f}s</text>')

    for p in cached_pts:
        px, py = sx(p["req_tps"]), sy(p["total_tps"])
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{c_cached}" stroke="#ffffff" stroke-width="1.8"/>')
        dx, dy, anchor = cached_offsets[p["conc"]]
        lines.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="pt-label" fill="{c_cached}">B={p["conc"]} ({p["req_tps"]:.1f} / {p["total_tps"]:.0f})</text>')
        lines.append(f'<text x="{px + dx:.1f}" y="{py + dy + 12:.1f}" text-anchor="{anchor}" class="pt-sub">TTFT {p["ttft_ms"]/1000:.2f}s</text>')

    p_cold_max = cold_pts[-1]
    lines.append(f'<text x="{sx(p_cold_max["peak_req_tps"]) + 8:.1f}" y="{sy(p_cold_max["peak_tps"]) + 4:.1f}" class="peak-tag" fill="{c_cold}">Peak B=8: {p_cold_max["peak_tps"]:.0f} tok/s</text>')
    p_cached_max = cached_pts[-1]
    lines.append(f'<text x="{sx(p_cached_max["peak_req_tps"]):.1f}" y="{sy(p_cached_max["peak_tps"]) - 10:.1f}" text-anchor="middle" class="peak-tag" fill="{c_cached}">Peak B=8: {p_cached_max["peak_tps"]:.0f} tok/s</text>')

    lx, ly, lw, lh = ml + pw - 332, mt + 14, 318, 112
    lines.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#d1d5db" stroke-width="1"/>')
    for i, (col, dash, sw, label) in enumerate([
        (c_cold, "", 3.0, "1K in / 256 out (cold, avg decode)"),
        (c_cold_peak, "6,4", 2.0, "1K in / 256 out (cold, peak decode)"),
        (c_cached, "", 3.0, "32K cached + 1K delta / 256 out (avg)"),
        (c_cached_peak, "6,4", 2.0, "32K cached + 1K delta / 256 out (peak)"),
    ]):
        iy = ly + 22 + i * 23
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx + 14}" y1="{iy}" x2="{lx + 42}" y2="{iy}" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')
        if not dash:
            lines.append(f'<circle cx="{lx + 28}" cy="{iy}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        lines.append(f'<text x="{lx + 52}" y="{iy + 4}" class="legend">{label}</text>')

    lines.append(
        f'<text x="{ml}" y="{H - 8}" class="note">'
        "Point labels: B=concurrency (per-agent tok/s / aggregate tok/s), average TTFT. "
        "32K prefix cache reduces TTFT 16.8× at B=1 (16.1s → 0.96s) and 18.9× at B=8 (86.6s → 4.59s).</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines)


def build_comparison_svg(t_cold, s_cold, t_cached, s_cached) -> str:
    W, H = 1240, 606
    ml, mr, mt, mb = 72, 32, 122, 78
    gap = 56
    pw = (W - ml - mr - gap) / 2
    ph = H - mt - mb

    c_tort = "#2563eb"
    c_tort_light = "#93c5fd"
    c_sgl = "#ea580c"
    c_sgl_light = "#fdba74"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>"
        "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }"
        ".title { font-size: 20px; font-weight: 700; fill: #111827; }"
        ".subtitle { font-size: 12.2px; fill: #4b5563; }"
        ".panel-title { font-size: 14px; font-weight: 700; fill: #111827; }"
        ".panel-sub { font-size: 11px; fill: #6b7280; }"
        ".axis-label { font-size: 12.2px; font-weight: 600; fill: #1f2937; }"
        ".tick { font-size: 11px; fill: #4b5563; }"
        ".pt-label { font-size: 10.2px; font-weight: 700; paint-order: stroke; stroke: #fafbfc; stroke-width: 3.8px; stroke-linejoin: round; }"
        ".pt-sub { font-size: 9.2px; fill: #4b5563; paint-order: stroke; stroke: #fafbfc; stroke-width: 3.2px; stroke-linejoin: round; }"
        ".legend { font-size: 11.5px; font-weight: 600; fill: #1f2937; }"
        ".note { font-size: 10.5px; fill: #6b7280; }"
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{ml}" y="32" class="title">Tortoise v0.1.1 (qwen4-engine) vs. SGLang (lmsysorg/sglang:qwen4) — NVIDIA GB10</text>',
        f'<text x="{ml}" y="52" class="subtitle">'
        "Same GPU (DGX Spark GB10, 273 GB/s) · Same weights (Qwen4-35B-A3B-NVFP4, no DFlash) · Same llama-benchy sweep (B = 1, 2, 3, 4, 6, 8 · temp=0 · exact-tg=256)"
        "</text>",
    ]

    # Top centered legend strip
    ly = 72
    legend_items = [
        (ml, c_tort, "", 3.0, "Tortoise (avg decode)"),
        (ml + 178, c_tort_light, "5,3", 2.0, "Tortoise (peak)"),
        (ml + 324, c_sgl, "", 3.0, "SGLang (avg decode)"),
        (ml + 498, c_sgl_light, "5,3", 2.0, "SGLang (peak)"),
    ]
    for lx, col, dash, sw, text in legend_items:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 26}" y2="{ly}" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')
        if not dash:
            lines.append(f'<circle cx="{lx + 13}" cy="{ly}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        lines.append(f'<text x="{lx + 33}" y="{ly + 4}" class="legend">{text}</text>')

    def draw_panel(x0, title, sub, t_pts, s_pts, x_max, y_max, y_step, t_off, s_off):
        def sx(x):
            return x0 + (x / x_max) * pw

        def sy(y):
            return mt + ph - (y / y_max) * ph

        lines.append(f'<text x="{x0}" y="{mt - 18}" class="panel-title">{title}</text>')
        lines.append(f'<text x="{x0 + pw}" y="{mt - 18}" text-anchor="end" class="panel-sub">{sub}</text>')
        lines.append(f'<rect x="{x0}" y="{mt}" width="{pw}" height="{ph}" fill="#fafbfc" stroke="#d1d5db" stroke-width="1"/>')

        for x in range(0, int(x_max) + 1, 10):
            px = sx(x)
            lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="#e5e9f0" stroke-width="1"/>')
            lines.append(f'<text x="{px:.1f}" y="{mt + ph + 18}" text-anchor="middle" class="tick">{x}</text>')

        for y in range(0, int(y_max) + 1, y_step):
            py = sy(y)
            lines.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0 + pw}" y2="{py:.1f}" stroke="#e5e9f0" stroke-width="1"/>')
            lines.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" class="tick">{y}</text>')

        lines.append(f'<line x1="{x0}" y1="{mt + ph}" x2="{x0 + pw}" y2="{mt + ph}" stroke="#4c566a" stroke-width="1.2"/>')
        lines.append(f'<line x1="{x0}" y1="{mt}" x2="{x0}" y2="{mt + ph}" stroke="#4c566a" stroke-width="1.2"/>')
        lines.append(
            f'<text x="{x0 + pw / 2:.1f}" y="{H - 30}" text-anchor="middle" class="axis-label">'
            "Per-Agent Decode Speed (tok/s/user) →</text>"
        )

        def poly(pts, xk, yk, col, sw, dash=""):
            coords = " ".join(f"{sx(p[xk]):.1f},{sy(p[yk]):.1f}" for p in pts)
            da = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} stroke-linejoin="round" stroke-linecap="round" points="{coords}"/>')

        poly(t_pts, "peak_req_tps", "peak_tps", c_tort_light, 1.8, "5,3")
        poly(s_pts, "peak_req_tps", "peak_tps", c_sgl_light, 1.8, "5,3")
        poly(t_pts, "req_tps", "total_tps", c_tort, 2.8)
        poly(s_pts, "req_tps", "total_tps", c_sgl, 2.8)

        for pts, col, offsets, show_ttft_set in [
            (t_pts, c_tort, t_off, {1, 4, 8}),
            (s_pts, c_sgl, s_off, {1, 4, 8}),
        ]:
            for p in pts:
                px, py = sx(p["req_tps"]), sy(p["total_tps"])
                lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{col}" stroke="#ffffff" stroke-width="1.6"/>')
                if p["conc"] in offsets:
                    dx, dy, anc = offsets[p["conc"]]
                    lines.append(
                        f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}" class="pt-label" fill="{col}">'
                        f'B={p["conc"]} ({p["req_tps"]:.1f}/{p["total_tps"]:.0f})</text>'
                    )
                    if p["conc"] in show_ttft_set:
                        lines.append(
                            f'<text x="{px + dx:.1f}" y="{py + dy + 11:.1f}" text-anchor="{anc}" class="pt-sub">'
                            f'TTFT {p["ttft_ms"]/1000:.2f}s</text>'
                        )

    # Left panel: Cold 1K / 256
    draw_panel(
        ml,
        "A. Cold Short Context (1K in / 256 out)",
        "depth=0, --no-cache",
        t_cold,
        s_cold,
        x_max=74.0,
        y_max=205.0,
        y_step=40,
        t_off={1: (0, -18, "end"), 2: (6, -12, "start"), 4: (-10, 18, "end"), 8: (-8, -6, "end")},
        s_off={1: (8, 12, "start"), 2: (8, 14, "start"), 4: (8, -10, "start"), 8: (8, -6, "start")},
    )

    # Right panel: Cached 32K + 1K / 256
    draw_panel(
        ml + pw + gap,
        "B. Coding-Agent Cached Prefix (32K + 1K / 256)",
        "depth=32768, --enable-prefix-caching",
        t_cached,
        s_cached,
        x_max=60.0,
        y_max=130.0,
        y_step=20,
        t_off={1: (0, -18, "middle"), 2: (8, -10, "start"), 4: (8, -10, "start"), 6: (8, -12, "start"), 8: (-6, 18, "end")},
        s_off={1: (6, 16, "start"), 2: (8, 14, "start"), 4: (8, 14, "start"), 8: (8, 14, "start")},
    )

    lines.append(
        f'<text x="20" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 20 {mt + ph / 2:.1f})">Total Decode Throughput (tok/s)</text>'
    )
    lines.append(
        f'<text x="{ml}" y="{H - 8}" class="note">'
        "B=1 cold: Tortoise v0.1.1 1.97× faster (69.4 vs 35.2 tok/s). "
        "32K coding-agent sweep: Tortoise leads at all B=1..8 (1.63×–2.93× aggregate tok/s, 7.3×–9.0× faster TTFT via hybrid GDN/KV prefix cache). "
        "Cold startup: Tortoise ~30s vs SGLang ~8m."
        "</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines)


def main():
    bench_dir = Path(__file__).resolve().parent
    t_cold = parse_benchy_md(bench_dir / "ti_curve_cold_1k_256.md", "tg256", "pp1024")
    t_cached = parse_benchy_md(bench_dir / "ti_curve_cached_32k_1k_256.md", "tg256 @ d32768", "pp1024 @ d32768")

    svg1 = build_tortoise_svg(t_cold, t_cached)
    (bench_dir / "throughput_interactivity_gb10.svg").write_text(svg1)
    render_png(svg1, bench_dir / "throughput_interactivity_gb10.png", 980, 580)

    s_cold_path = bench_dir / "sglang_ti_curve_cold_1k_256.md"
    s_cached_path = bench_dir / "sglang_ti_curve_cached_32k_1k_256.md"
    if s_cold_path.exists() and s_cached_path.exists():
        s_cold = parse_benchy_md(s_cold_path, "tg256", "pp1024")
        s_cached = parse_benchy_md(s_cached_path, "tg256 @ d32768", "pp1024 @ d32768")
        svg2 = build_comparison_svg(t_cold, s_cold, t_cached, s_cached)
        (bench_dir / "tortoise_vs_sglang_gb10.svg").write_text(svg2)
        render_png(svg2, bench_dir / "tortoise_vs_sglang_gb10.png", 1240, 606)


if __name__ == "__main__":
    main()
