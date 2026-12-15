#!/usr/bin/env python3
"""Generate publication-quality Throughput-Interactivity Pareto curve (SVG + PNG)
from Tortoise SparkModelBench RigMark Concurrency runs (C = 1, 2, 4, 8):
  benchmarks/throughput_interactivity_gb10.{svg,png}
"""

import subprocess
import sys
from pathlib import Path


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


def build_ti_svg() -> str:
    W, H = 980, 580
    ml, mr, mt, mb = 82, 46, 86, 78
    pw = W - ml - mr
    ph = H - mt - mb

    # Official SparkModelBench RigMark Concurrency (code prompts, 256 out, median of 3 rounds)
    v0115 = [
        {"c": 1, "stream": 120.47, "agg": 114.70, "ttft": 0.11},
        {"c": 2, "stream": 67.80, "agg": 122.58, "ttft": 0.14},
        {"c": 4, "stream": 49.58, "agg": 187.61, "ttft": 0.31},
        {"c": 8, "stream": 31.03, "agg": 222.95, "ttft": 0.42},
    ]
    v018 = [
        {"c": 1, "stream": 105.12, "agg": 94.75, "ttft": 0.28},
        {"c": 2, "stream": 54.57, "agg": 99.82, "ttft": 0.34},
        {"c": 4, "stream": 40.54, "agg": 147.35, "ttft": 0.66},
        {"c": 8, "stream": 24.36, "agg": 181.75, "ttft": 0.79},
    ]

    x_min, x_max = 0.0, 140.0
    y_min, y_max = 0.0, 250.0

    def sx(x: float) -> float:
        return ml + (x - x_min) / (x_max - x_min) * pw

    def sy(y: float) -> float:
        return mt + ph - (y - y_min) / (y_max - y_min) * ph

    c_v16 = "#2563eb"
    c_v15 = "#94a3b8"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>"
        "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }"
        ".title { font-size: 20px; font-weight: 700; fill: #0f172a; }"
        ".subtitle { font-size: 12.5px; fill: #475569; }"
        ".axis-label { font-size: 13px; font-weight: 600; fill: #1e293b; }"
        ".tick { font-size: 11.5px; fill: #475569; }"
        ".pt-label { font-size: 11.2px; font-weight: 700; paint-order: stroke; stroke: #fafbfc; stroke-width: 4px; stroke-linejoin: round; }"
        ".pt-sub { font-size: 10px; fill: #475569; paint-order: stroke; stroke: #fafbfc; stroke-width: 3.5px; stroke-linejoin: round; }"
        ".legend { font-size: 12px; fill: #1e293b; }"
        ".note { font-size: 10.5px; fill: #64748b; }"
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#fafbfc" stroke="#d1d5db" stroke-width="1"/>',
        f'<text x="{ml}" y="34" class="title">Tortoise (qwen4-engine) — Throughput–Interactivity Curve (v0.1.15)</text>',
        f'<text x="{ml}" y="54" class="subtitle">'
        "NVIDIA DGX Spark (GB10, 273 GB/s) · Qwen4-35B-A3B-NVFP4 · Dual NVFP4/FP8 + Graphed Batched DFlash2 · RigMark Code (C = 1..8)"
        "</text>",
    ]

    for x in range(0, 141, 20):
        px = sx(x)
        lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="tick">{x}</text>')

    for y in range(0, 251, 25):
        py = sy(y)
        lines.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 10}" y="{py + 4:.1f}" text-anchor="end" class="tick">{y}</text>')

    lines.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#475569" stroke-width="1.3"/>')
    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#475569" stroke-width="1.3"/>')
    lines.append(
        f'<text x="{ml + pw / 2:.1f}" y="{H - 28}" text-anchor="middle" class="axis-label">'
        "Interactivity — Per-Stream Decode Speed (tok/s/agent)  →  Faster single agent</text>"
    )
    lines.append(
        f'<text x="24" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 24 {mt + ph / 2:.1f})">Aggregate Throughput (tok/s, incl. prefill &amp; scheduling)</text>'
    )

    def polyline(pts, color, width, dash=""):
        coords = " ".join(f"{sx(p['stream']):.1f},{sy(p['agg']):.1f}" for p in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{dash_attr} stroke-linejoin="round" stroke-linecap="round" points="{coords}"/>')

    polyline(v018, c_v15, 2.4, "6,4")
    polyline(v0115, c_v16, 3.2)

    for p in v018:
        px, py = sx(p["stream"]), sy(p["agg"])
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="#ffffff" stroke="{c_v15}" stroke-width="2"/>')

    offsets_new = {
        1: (0, -24, "middle"),
        2: (10, -20, "start"),
        4: (12, -14, "start"),
        8: (12, -6, "start"),
    }
    offsets_old = {
        1: (0, 22, "middle"),
        2: (-8, 22, "end"),
        4: (-10, 18, "end"),
        8: (-10, 18, "end"),
    }

    for p in v0115:
        px, py = sx(p["stream"]), sy(p["agg"])
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{c_v16}" stroke="#ffffff" stroke-width="2"/>')
        dx, dy, anchor = offsets_new[p["c"]]
        lines.append(
            f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="pt-label" fill="{c_v16}">'
            f'C={p["c"]}: {p["agg"]:.1f} agg / {p["stream"]:.1f} stream</text>'
        )
        lines.append(
            f'<text x="{px + dx:.1f}" y="{py + dy + 13:.1f}" text-anchor="{anchor}" class="pt-sub">'
            f'TTFT {p["ttft"]:.2f}s</text>'
        )

    for p in v018:
        px, py = sx(p["stream"]), sy(p["agg"])
        dx, dy, anchor = offsets_old[p["c"]]
        lines.append(
            f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="pt-sub" fill="#64748b">'
            f'v0.1.8 C={p["c"]}: {p["agg"]:.1f} / {p["stream"]:.1f}</text>'
        )

    # Legend box (top-right inside plot)
    lx, ly = ml + pw - 414, mt + 14
    lines.append(f'<rect x="{lx}" y="{ly}" width="402" height="64" rx="7" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1" stroke-width="1"/>')
    lines.append(f'<line x1="{lx + 14}" y1="{ly + 22}" x2="{lx + 42}" y2="{ly + 22}" stroke="{c_v16}" stroke-width="3.2"/>')
    lines.append(f'<circle cx="{lx + 28}" cy="{ly + 22}" r="4.5" fill="{c_v16}"/>')
    lines.append(f'<text x="{lx + 52}" y="{ly + 26}" class="legend" font-weight="600">v0.1.15 — Dual NVFP4/FP8 + CUDA-Graphed Batch DFlash2</text>')

    lines.append(f'<line x1="{lx + 14}" y1="{ly + 46}" x2="{lx + 42}" y2="{ly + 46}" stroke="{c_v15}" stroke-width="2.4" stroke-dasharray="6,4"/>')
    lines.append(f'<circle cx="{lx + 28}" cy="{ly + 46}" r="4" fill="#ffffff" stroke="{c_v15}" stroke-width="2"/>')
    lines.append(f'<text x="{lx + 52}" y="{ly + 50}" class="legend" fill="#475569">v0.1.8 — Adaptive DFlash2 + Zero-Scatter MoE baseline</text>')

    lines.append(
        f'<text x="{ml}" y="{H - 8}" class="note">'
        "Source: Official SparkModelBench RigMark Concurrency lane (code prompts, 256 out, median of 3 rounds, temp=0, 69.4 composite)."
        "</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines)


def main():
    bdir = Path(__file__).resolve().parent
    svg = build_ti_svg()
    svg_path = bdir / "throughput_interactivity_gb10.svg"
    png_path = bdir / "throughput_interactivity_gb10.png"
    svg_path.write_text(svg)
    print(f"Wrote {svg_path}")
    render_png(svg, png_path, 980, 580)


if __name__ == "__main__":
    main()
