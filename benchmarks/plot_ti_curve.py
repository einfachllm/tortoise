#!/usr/bin/env python3
"""Generate publication-quality Throughput-Interactivity Pareto curve (SVG + PNG)
from llama-benchy Markdown output tables.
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


def build_svg(cold_pts, cached_pts) -> str:
    W, H = 980, 580
    ml, mr, mt, mb = 82, 42, 86, 78
    pw = W - ml - mr
    ph = H - mt - mb

    x_min, x_max = 0.0, 75.0
    y_min, y_max = 0.0, 165.0

    def sx(x):
        return ml + (x - x_min) / (x_max - x_min) * pw

    def sy(y):
        return mt + ph - (y - y_min) / (y_max - y_min) * ph

    # Colors (clean dark-slate on white, SemiAnalysis / modern paper aesthetic)
    bg = "#ffffff"
    panel = "#fafbfc"
    grid = "#e5e9f0"
    axis = "#4c566a"
    text_dark = "#1f2937"
    text_muted = "#6b7280"

    c_cold = "#2563eb"        # vivid blue (1K/256 cold avg)
    c_cold_peak = "#93c5fd"   # light blue dashed (1K/256 cold peak)
    c_cached = "#059669"      # emerald (32K+1K/256 cached avg)
    c_cached_peak = "#6ee7b7" # light emerald dashed (32K+1K/256 cached peak)

    lines = []
    lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
    )
    lines.append(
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
        "</style>"
    )

    # Background & plot area
    lines.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{bg}"/>')
    lines.append(
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="{panel}" stroke="#d1d5db" stroke-width="1"/>'
    )

    # Title & subtitle
    lines.append(
        f'<text x="{ml}" y="34" class="title">Tortoise (qwen4-engine) — Throughput–Interactivity Curve</text>'
    )
    lines.append(
        f'<text x="{ml}" y="54" class="subtitle">'
        "NVIDIA DGX Spark (GB10, 273 GB/s LPDDR5X) · Qwen4-35B-A3B-NVFP4 · llama-benchy (B = 1, 2, 3, 4, 6, 8 · temp=0 · exact-tg=256)"
        "</text>"
    )

    # Grid lines & ticks
    for x in range(0, 80, 10):
        px = sx(x)
        lines.append(
            f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="{grid}" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{px:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="tick">{x}</text>'
        )

    for y in range(0, 161, 20):
        py = sy(y)
        lines.append(
            f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="{grid}" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{ml - 10}" y="{py + 4:.1f}" text-anchor="end" class="tick">{y}</text>'
        )

    # Axes
    lines.append(
        f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="{axis}" stroke-width="1.3"/>'
    )
    lines.append(
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="{axis}" stroke-width="1.3"/>'
    )

    # Axis labels
    lines.append(
        f'<text x="{ml + pw / 2:.1f}" y="{H - 28}" text-anchor="middle" class="axis-label">'
        "Interactivity — Per-Agent Decode Speed (tok/s/user)  →  Faster single agent"
        "</text>"
    )
    lines.append(
        f'<text x="24" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 24 {mt + ph / 2:.1f})">'
        "Total Decode Throughput (tok/s)"
        "</text>"
    )

    def polyline(pts, x_key, y_key, color, width, dash=""):
        coords = " ".join(f"{sx(p[x_key]):.1f},{sy(p[y_key]):.1f}" for p in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{dash_attr} '
            f'stroke-linejoin="round" stroke-linecap="round" points="{coords}"/>'
        )

    # Plot peak dashed curves first (behind main solid curves)
    polyline(cold_pts, "peak_req_tps", "peak_tps", c_cold_peak, 2.0, "6,4")
    polyline(cached_pts, "peak_req_tps", "peak_tps", c_cached_peak, 2.0, "6,4")

    # Main solid average curves
    polyline(cold_pts, "req_tps", "total_tps", c_cold, 3.0)
    polyline(cached_pts, "req_tps", "total_tps", c_cached, 3.0)

    # Peak markers (hollow small circles)
    for p in cold_pts:
        lines.append(
            f'<circle cx="{sx(p["peak_req_tps"]):.1f}" cy="{sy(p["peak_tps"]):.1f}" r="3.5" '
            f'fill="#ffffff" stroke="{c_cold}" stroke-width="1.5"/>'
        )
    for p in cached_pts:
        lines.append(
            f'<circle cx="{sx(p["peak_req_tps"]):.1f}" cy="{sy(p["peak_tps"]):.1f}" r="3.5" '
            f'fill="#ffffff" stroke="{c_cached}" stroke-width="1.5"/>'
        )

    # Custom label offsets to avoid any overlap with lines or neighbors
    cold_offsets = {
        1: (-2, -26, "end"),
        2: (0, -24, "start"),
        3: (-6, 18, "end"),
        4: (-8, 18, "end"),
        6: (6, -24, "start"),
        8: (-10, -10, "end"),
    }
    cached_offsets = {
        1: (0, 22, "middle"),
        2: (0, 22, "middle"),
        3: (0, 24, "start"),
        4: (-4, 24, "middle"),
        6: (-4, -22, "middle"),
        8: (-6, 22, "middle"),
    }

    for p in cold_pts:
        px, py = sx(p["req_tps"]), sy(p["total_tps"])
        lines.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{c_cold}" stroke="#ffffff" stroke-width="1.8"/>'
        )
        dx, dy, anchor = cold_offsets.get(p["conc"], (8, -10, "start"))
        ttft_s = p["ttft_ms"] / 1000.0
        lines.append(
            f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="pt-label" fill="{c_cold}">'
            f'B={p["conc"]} ({p["req_tps"]:.1f} / {p["total_tps"]:.0f})'
            "</text>"
        )
        lines.append(
            f'<text x="{px + dx:.1f}" y="{py + dy + 12:.1f}" text-anchor="{anchor}" class="pt-sub">'
            f'TTFT {ttft_s:.2f}s'
            "</text>"
        )

    for p in cached_pts:
        px, py = sx(p["req_tps"]), sy(p["total_tps"])
        lines.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{c_cached}" stroke="#ffffff" stroke-width="1.8"/>'
        )
        dx, dy, anchor = cached_offsets.get(p["conc"], (8, 14, "start"))
        ttft_s = p["ttft_ms"] / 1000.0
        lines.append(
            f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="pt-label" fill="{c_cached}">'
            f'B={p["conc"]} ({p["req_tps"]:.1f} / {p["total_tps"]:.0f})'
            "</text>"
        )
        lines.append(
            f'<text x="{px + dx:.1f}" y="{py + dy + 12:.1f}" text-anchor="{anchor}" class="pt-sub">'
            f'TTFT {ttft_s:.2f}s'
            "</text>"
        )

    # Annotate peak B=8 endpoints
    p_cold_max = cold_pts[-1]
    lines.append(
        f'<text x="{sx(p_cold_max["peak_req_tps"]) + 8:.1f}" y="{sy(p_cold_max["peak_tps"]) + 4:.1f}" '
        f'class="peak-tag" fill="{c_cold}">Peak B=8: {p_cold_max["peak_tps"]:.0f} tok/s</text>'
    )
    p_cached_max = cached_pts[-1]
    lines.append(
        f'<text x="{sx(p_cached_max["peak_req_tps"]):.1f}" y="{sy(p_cached_max["peak_tps"]) - 10:.1f}" '
        f'text-anchor="middle" class="peak-tag" fill="{c_cached}">Peak B=8: {p_cached_max["peak_tps"]:.0f} tok/s</text>'
    )

    # Legend box (top-right inside plot)
    lx, ly, lw, lh = ml + pw - 332, mt + 14, 318, 112
    lines.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#d1d5db" stroke-width="1"/>'
    )
    items = [
        (c_cold, "", 3.0, "1K in / 256 out (cold, avg decode)"),
        (c_cold_peak, "6,4", 2.0, "1K in / 256 out (cold, peak decode)"),
        (c_cached, "", 3.0, "32K cached + 1K delta / 256 out (avg)"),
        (c_cached_peak, "6,4", 2.0, "32K cached + 1K delta / 256 out (peak)"),
    ]
    for i, (col, dash, sw, label) in enumerate(items):
        iy = ly + 22 + i * 23
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{lx + 14}" y1="{iy}" x2="{lx + 42}" y2="{iy}" stroke="{col}" stroke-width="{sw}"{dash_attr}/>'
        )
        if not dash:
            lines.append(
                f'<circle cx="{lx + 28}" cy="{iy}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>'
            )
        lines.append(f'<text x="{lx + 52}" y="{iy + 4}" class="legend">{label}</text>')

    # Footer note
    lines.append(
        f'<text x="{ml}" y="{H - 8}" class="note">'
        "Point labels: B=concurrency (per-agent tok/s / aggregate tok/s), average TTFT. "
        "32K prefix cache reduces TTFT 18.9× at B=1 (26.0s → 1.37s) and 22.9× at B=8 (119.5s → 5.21s)."
        "</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines)


def main():
    bench_dir = Path(__file__).resolve().parent
    cold_md = bench_dir / "ti_curve_cold_1k_256.md"
    cached_md = bench_dir / "ti_curve_cached_32k_1k_256.md"

    cold_pts = parse_benchy_md(cold_md, "tg256", "pp1024")
    cached_pts = parse_benchy_md(cached_md, "tg256 @ d32768", "pp1024 @ d32768")

    if not cold_pts or not cached_pts:
        print(f"Failed to parse points: cold={len(cold_pts)}, cached={len(cached_pts)}", file=sys.stderr)
        sys.exit(1)

    svg = build_svg(cold_pts, cached_pts)
    svg_path = bench_dir / "throughput_interactivity_gb10.svg"
    svg_path.write_text(svg)
    print(f"Wrote {svg_path}")

    # Render 2x crisp PNG via headless Chrome if available
    png_path = bench_dir / "throughput_interactivity_gb10.png"
    html_path = Path("/tmp/ti_curve_render.html")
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
                "--window-size=980,580",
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


if __name__ == "__main__":
    main()
