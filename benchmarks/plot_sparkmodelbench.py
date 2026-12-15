#!/usr/bin/env python3
"""Generate publication-quality SparkModelBench progression chart (SVG + PNG)
for Tortoise on NVIDIA DGX Spark (GB10, tp1-128gb, Qwen4-35B-A3B-NVFP4):
  benchmarks/sparkmodelbench_progress_gb10.{svg,png}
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


def build_svg() -> tuple[str, int, int]:
    W = 1140
    # Versions and pillar scores (Quality/25, Fidelity/20, C4/20, Prefill/15, Decode/12, Concurrency/8)
    versions = [
        {
            "label": "v0.1.4",
            "sub": "NVFP4 + MTP-1",
            "total": 62.3,
            "pillars": [21.7, 13.5, 12.1, 9.0, 3.5, 2.5],
            "stats": "86.8 code · 92.4 struct · 10/12 Qual · 13.5/20 Fid · 35.3s C4",
        },
        {
            "label": "v0.1.5",
            "sub": "FP8 Dense/HC + Q2/BF16 + MTP-1",
            "total": 64.3,
            "pillars": [18.3, 20.0, 11.5, 8.8, 3.4, 2.3],
            "stats": "85.0 code · 90.6 struct · 8/12 Qual · 20.0/20 Fid · 39.5s C4",
        },
        {
            "label": "v0.1.6",
            "sub": "FP8/Q2 + DFlash2 + L2-HC + FP8 TC",
            "total": 68.2,
            "pillars": [21.7, 20.0, 11.5, 9.0, 3.7, 2.4],
            "stats": "90.4 code · 126.3 struct · 10/12 Qual · 20.0/20 Fid · 36.1s C4 · 4,028 tok/s 32K",
        },
        {
            "label": "v0.1.7",
            "sub": "Adaptive DFlash2 + FP32 Q2 + Coalesced HC",
            "total": 69.2,
            "pillars": [21.3, 20.0, 11.6, 9.1, 4.6, 2.6],
            "stats": "106.6 code · 178.5 struct · 10/12 Qual · 20.0/20 Fid · 35.1s C4 · 4,063 tok/s 32K",
        },
        {
            "label": "v0.1.8",
            "sub": "+ Zero-Scatter MoE + Pre-Quant Gather + HC512",
            "total": 66.6,
            "pillars": [19.7, 20.0, 11.0, 8.6, 4.6, 2.6],
            "stats": "110.6 code · 170.2 struct · 9/12 Qual · 20.0/20 Fid · 32.8s C4 · 4,706 tok/s 32K",
        },
        {
            "label": "v0.1.14",
            "sub": "Zero-Atomic MoE + 4w HC + Qwen4 Parity",
            "total": 67.4,
            "pillars": [19.7, 20.0, 11.0, 8.8, 5.0, 3.0],
            "stats": "122.1 code · 185.0 struct · 9/12 Qual · 20.0/20 Fid · 33.3s C4 · 5,011 tok/s 32K",
        },
        {
            "label": "v0.1.15",
            "sub": "Dual NVFP4/FP8 + 16K + Graphed DFlash2",
            "total": 69.4,
            "pillars": [21.7, 19.5, 11.2, 8.9, 4.8, 3.3],
            "stats": "125.3 code · 187.6 C4 · 222.9 C8 · 10/12 Qual · 31.5s C4 · 5,165 tok/s 32K",
        },
    ]
    pillar_names = ["Quality (25)", "Fidelity (20)", "Staggered C4 (20)", "Prefill (15)", "Decode (12)", "Concurrency (8)"]
    pillar_colors = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2"]

    ml, mr, mt = 275, 85, 118
    pw = W - ml - mr
    bar_h = 46
    gap = 38
    y_top = mt
    y_bot = mt + len(versions) * (bar_h + gap) - gap + 26
    card_y = y_bot + 36
    H = card_y + 74 + 28

    def x_of(v: float) -> float:
        return ml + (v / 100.0) * pw

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="36" y="42" font-size="22" font-weight="700" fill="#0f172a">Tortoise — SparkModelBench 7-Lane Progression (NVIDIA GB10)</text>',
        f'<text x="36" y="66" font-size="13.5" fill="#475569">Qwen4-35B-A3B-NVFP4 · 1× DGX Spark (tp1-128gb) · Official SparkIndex Composite (0–100)</text>',
    ]

    # Legend
    lx = 36
    ly = 92
    for name, col in zip(pillar_names, pillar_colors):
        parts.append(f'<rect x="{lx}" y="{ly - 11}" width="12" height="12" rx="2.5" fill="{col}"/>')
        parts.append(f'<text x="{lx + 17}" y="{ly}" font-size="12" fill="#334155" font-weight="500">{name}</text>')
        lx += len(name) * 7.2 + 34

    # Vertical gridlines (0..100 step 10)
    for v in range(0, 101, 10):
        x = x_of(v)
        stroke = "#cbd5e1" if v % 20 == 0 else "#f1f5f9"
        parts.append(f'<line x1="{x:.1f}" y1="{y_top - 10}" x2="{x:.1f}" y2="{y_bot}" stroke="{stroke}" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{y_bot + 18}" text-anchor="middle" font-size="11.5" fill="#64748b">{v}</text>')

    # Stacked bars
    for idx, ver in enumerate(versions):
        y = mt + idx * (bar_h + gap)
        is_latest = idx == len(versions) - 1
        fw = "700" if is_latest else "600"
        lc = "#0f172a" if is_latest else "#334155"
        parts.append(f'<text x="{ml - 14}" y="{y + 22}" text-anchor="end" font-size="16" font-weight="{fw}" fill="{lc}">{ver["label"]}</text>')
        parts.append(f'<text x="{ml - 14}" y="{y + 40}" text-anchor="end" font-size="11" fill="#64748b">{ver["sub"]}</text>')

        acc = 0.0
        for p_idx, val in enumerate(ver["pillars"]):
            x0 = x_of(acc)
            w = x_of(acc + val) - x0
            col = pillar_colors[p_idx]
            rx = 4 if (p_idx == 0 or p_idx == len(ver["pillars"]) - 1) else 0
            parts.append(f'<rect x="{x0:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="{rx}" fill="{col}" opacity="{1.0 if is_latest else 0.85}"/>')
            if w >= 34:
                parts.append(
                    f'<text x="{x0 + w / 2:.1f}" y="{y + bar_h / 2 + 5:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#ffffff">{val:.1f}</text>'
                )
            acc += val

        x_end = x_of(acc)
        delta_txt = f" (+{ver['total'] - 62.3:.1f})" if idx > 0 else ""
        parts.append(
            f'<text x="{x_end + 10:.1f}" y="{y + bar_h / 2 + 6:.1f}" font-size="16" font-weight="700" fill="{lc}">{ver["total"]:.1f}{delta_txt}</text>'
        )
        parts.append(
            f'<text x="{ml}" y="{y + bar_h + 16}" font-size="11.5" fill="#475569">{ver["stats"]}</text>'
        )

    # Bottom highlight cards for v0.1.15
    cards = [
        ("Quality & Fidelity", "10/12 · 0.926 NLL", "23/24 2-hop needles · 0 non-finite"),
        ("Decode (15/15 gates)", "125.3 / 152.4 tok/s", "peak 146.4 code · 211.6 struct"),
        ("Cold Prefill (32K)", "5,165 tok/s", "4.95M tok/s 262K warm replay"),
        ("Concurrency (C4 / C8)", "187.6 / 222.9 tok/s", "peak 234.4 C8 · 31.54s staggered C4"),
    ]
    cw = (W - 72 - 36) / 4
    for i, (title, val, sub) in enumerate(cards):
        cx = 36 + i * (cw + 12)
        parts.append(f'<rect x="{cx:.1f}" y="{card_y}" width="{cw:.1f}" height="74" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{cx + 14:.1f}" y="{card_y + 22}" font-size="11.5" font-weight="600" fill="#64748b">{title}</text>')
        parts.append(f'<text x="{cx + 14:.1f}" y="{card_y + 46}" font-size="18" font-weight="700" fill="#0f172a">{val}</text>')
        parts.append(f'<text x="{cx + 14:.1f}" y="{card_y + 63}" font-size="11" fill="#475569">{sub}</text>')

    parts.append("</svg>")
    return "\n".join(parts), W, H


def main():
    bdir = Path(__file__).resolve().parent
    svg, W, H = build_svg()
    svg_path = bdir / "sparkmodelbench_progress_gb10.svg"
    png_path = bdir / "sparkmodelbench_progress_gb10.png"
    svg_path.write_text(svg)
    print(f"Wrote {svg_path}")
    render_png(svg, png_path, W, H)


if __name__ == "__main__":
    main()
