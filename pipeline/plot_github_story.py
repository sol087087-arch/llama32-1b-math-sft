#!/usr/bin/env python3
"""Generate lightweight SVG charts for the GitHub-facing project story."""

from __future__ import annotations

from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"


RUNS = [
    {
        "name": "legacy_math_v1",
        "short": "22k legacy",
        "size_k": 22,
        "deltas": {
            "GSM8K": 0.023,
            "SVAMP old": 0.110,
            "SVAMP boxed": 0.020,
            "MATH500": -0.002,
            "Holdout": 0.041,
            "MMLU": 0.025,
            "ARC": -0.005,
            "HellaSwag": 0.000,
        },
    },
    {
        "name": "short_math_v1_final",
        "short": "31k v1 final",
        "size_k": 31,
        "deltas": {
            "GSM8K": 0.027,
            "SVAMP old": 0.177,
            "SVAMP boxed": 0.007,
            "MATH500": 0.018,
            "Holdout": 0.015,
            "MMLU": -0.010,
            "ARC": -0.030,
            "HellaSwag": 0.000,
        },
    },
    {
        "name": "mixed_clean_v2",
        "short": "39k mixed",
        "size_k": 39,
        "deltas": {
            "GSM8K": 0.010,
            "SVAMP old": 0.127,
            "SVAMP boxed": 0.057,
            "MATH500": 0.016,
            "Holdout": 0.034,
            "MMLU": -0.015,
            "ARC": -0.035,
            "HellaSwag": -0.005,
        },
    },
    {
        "name": "short_math_v3_50k",
        "short": "50k v3",
        "size_k": 50,
        "deltas": {
            "GSM8K": 0.023,
            "SVAMP old": 0.137,
            "SVAMP boxed": 0.087,
            "MATH500": 0.042,
            "Holdout": 0.026,
            "MMLU": 0.000,
            "ARC": -0.040,
            "HellaSwag": -0.020,
        },
    },
    {
        "name": "short_math_v1_checkpoint_3937",
        "short": "31k ckpt-3937",
        "size_k": 31,
        "deltas": {
            "GSM8K": 0.063,
            "SVAMP old": 0.177,
            "SVAMP boxed": -0.020,
            "MATH500": 0.014,
            "Holdout": 0.056,
            "MMLU": 0.000,
            "ARC": -0.030,
            "HellaSwag": -0.005,
        },
    },
    {
        "name": "short_math_v1_checkpoint_3750",
        "short": "31k ckpt-3750",
        "size_k": 31,
        "deltas": {
            "GSM8K": 0.053,
            "SVAMP old": 0.160,
            "SVAMP boxed": 0.020,
            "MATH500": 0.006,
            "Holdout": 0.045,
            "MMLU": 0.000,
            "ARC": -0.040,
            "HellaSwag": 0.000,
        },
    },
]

SIZE_SERIES = [RUNS[0], RUNS[1], RUNS[2], RUNS[3]]
CHAMPION_SERIES = [RUNS[5], RUNS[4], RUNS[3]]
MATH_METRICS = ["GSM8K", "SVAMP old", "SVAMP boxed", "MATH500", "Holdout"]
GENERAL_METRICS = ["MMLU", "ARC", "HellaSwag"]
COLORS = {
    "GSM8K": "#0f766e",
    "SVAMP old": "#2563eb",
    "SVAMP boxed": "#d97706",
    "MATH500": "#dc2626",
    "Holdout": "#475569",
    "MMLU": "#0891b2",
    "ARC": "#b45309",
    "HellaSwag": "#64748b",
}

COMPOSITION = [
    ("strict v2 base", 11688, "#0f766e"),
    ("OpenRouter regen clean", 6641, "#2563eb"),
    ("recovered first pass", 547, "#64748b"),
    ("targeted agentic clean", 2433, "#d97706"),
    ("selected repair", 52, "#dc2626"),
]


def svg(width: int, height: int, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">
  <rect width="100%" height="100%" fill="#fbfaf7"/>
  <style>
    text {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; fill: #1f2937; }}
    .title {{ font-size: 22px; font-weight: 750; }}
    .subtitle {{ font-size: 13px; fill: #64748b; }}
    .axis {{ stroke: #94a3b8; stroke-width: 1; }}
    .grid {{ stroke: #e2e8f0; stroke-width: 1; }}
    .label {{ font-size: 12px; fill: #475569; }}
    .small {{ font-size: 11px; fill: #64748b; }}
    .legend {{ font-size: 12px; fill: #334155; }}
  </style>
{body}
</svg>
"""


def write(name: str, content: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(content, encoding="utf-8")


def pct(value: float) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}{value * 100:.1f}pp"


def line_chart() -> str:
    width, height = 980, 620
    left, right, top, bottom = 78, 250, 82, 92
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_min, x_max = 20, 52
    y_min, y_max = -0.05, 0.20

    def x(size_k: float) -> float:
        return left + (size_k - x_min) / (x_max - x_min) * plot_w

    def y(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    parts = [
        '<text x="36" y="38" class="title">Dataset size vs benchmark delta</text>',
        '<text x="36" y="60" class="subtitle">Paired SFT minus base accuracy. Larger is better; below zero means regression.</text>',
    ]
    for tick in [-0.05, 0.00, 0.05, 0.10, 0.15, 0.20]:
        yy = y(tick)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-12}" y="{yy+4:.1f}" text-anchor="end" class="label">{pct(tick)}</text>')
    for size in [22, 31, 39, 50]:
        xx = x(size)
        parts.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{height-bottom}" class="grid"/>')
        parts.append(f'<text x="{xx:.1f}" y="{height-bottom+28}" text-anchor="middle" class="label">{size}k</text>')
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" class="axis"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" class="axis"/>')
    parts.append(f'<line x1="{left}" y1="{y(0):.1f}" x2="{width-right}" y2="{y(0):.1f}" stroke="#334155" stroke-width="1.4"/>')

    for metric in MATH_METRICS + ["ARC", "HellaSwag"]:
        points = [(x(run["size_k"]), y(run["deltas"][metric])) for run in SIZE_SERIES]
        path = " ".join([("M" if i == 0 else "L") + f"{px:.1f},{py:.1f}" for i, (px, py) in enumerate(points)])
        color = COLORS[metric]
        dash = ' stroke-dasharray="5 4"' if metric in GENERAL_METRICS else ""
        parts.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.4"{dash}/>')
        for run, (px, py) in zip(SIZE_SERIES, points):
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{color}"><title>{escape(run["short"])} {escape(metric)} {pct(run["deltas"][metric])}</title></circle>')

    lx = width - right + 34
    ly = top + 10
    for i, metric in enumerate(MATH_METRICS + ["ARC", "HellaSwag"]):
        yy = ly + i * 28
        color = COLORS[metric]
        dash = ' stroke-dasharray="5 4"' if metric in GENERAL_METRICS else ""
        parts.append(f'<line x1="{lx}" y1="{yy}" x2="{lx+26}" y2="{yy}" stroke="{color}" stroke-width="2.8"{dash}/>')
        parts.append(f'<text x="{lx+36}" y="{yy+4}" class="legend">{escape(metric)}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height-28}" text-anchor="middle" class="label">Approximate dataset size</text>')
    parts.append(f'<text x="22" y="{top + plot_h / 2:.1f}" transform="rotate(-90 22 {top + plot_h / 2:.1f})" text-anchor="middle" class="label">Accuracy delta vs paired base</text>')
    return svg(width, height, "\n".join("  " + p for p in parts))


def heatmap() -> str:
    width, height = 1040, 560
    left, top = 260, 92
    cell_w, cell_h = 92, 54
    metrics = MATH_METRICS + GENERAL_METRICS
    rows = [
        RUNS[0],
        RUNS[1],
        RUNS[2],
        RUNS[5],
        RUNS[4],
        RUNS[3],
    ]

    def color(value: float) -> str:
        if value >= 0.10:
            return "#0f766e"
        if value >= 0.04:
            return "#5aa469"
        if value >= 0.01:
            return "#d9a441"
        if value >= -0.009:
            return "#e5e7eb"
        if value >= -0.029:
            return "#e98f78"
        return "#c2410c"

    parts = [
        '<text x="36" y="38" class="title">Benchmark deltas by run</text>',
        '<text x="36" y="60" class="subtitle">Green = improvement, orange/red = regression. Values are percentage-point deltas vs paired base.</text>',
    ]
    for j, metric in enumerate(metrics):
        x = left + j * cell_w + cell_w / 2
        parts.append(f'<text x="{x:.1f}" y="{top-18}" text-anchor="middle" class="label">{escape(metric)}</text>')
    for i, run in enumerate(rows):
        y = top + i * cell_h
        parts.append(f'<text x="{left-18}" y="{y+cell_h/2+5:.1f}" text-anchor="end" class="label">{escape(run["short"])}</text>')
        for j, metric in enumerate(metrics):
            x = left + j * cell_w
            value = run["deltas"][metric]
            parts.append(f'<rect x="{x}" y="{y}" width="{cell_w-4}" height="{cell_h-4}" rx="7" fill="{color(value)}"/>')
            text_color = "#ffffff" if abs(value) >= 0.035 else "#1f2937"
            parts.append(f'<text x="{x + cell_w/2 - 2:.1f}" y="{y + cell_h/2 + 5:.1f}" text-anchor="middle" font-size="12" font-weight="650" fill="{text_color}">{pct(value)}</text>')
    parts.append('<text x="36" y="525" class="small">Note: checkpoint rows reuse the short_math_v1 dataset family but compare different saved adapters.</text>')
    return svg(width, height, "\n".join("  " + p for p in parts))


def tradeoff_scatter() -> str:
    width, height = 900, 600
    left, right, top, bottom = 90, 70, 88, 86
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_min, x_max = 0.02, 0.08
    y_min, y_max = -0.035, 0.01

    def math_avg(run: dict) -> float:
        return sum(run["deltas"][m] for m in MATH_METRICS) / len(MATH_METRICS)

    def general_avg(run: dict) -> float:
        return sum(run["deltas"][m] for m in GENERAL_METRICS) / len(GENERAL_METRICS)

    def x(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w

    def y(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    parts = [
        '<text x="36" y="38" class="title">Math gain vs general retention</text>',
        '<text x="36" y="60" class="subtitle">Higher and farther right is better. Bubble size reflects dataset size.</text>',
    ]
    for tick in [0.02, 0.04, 0.06, 0.08]:
        xx = x(tick)
        parts.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{height-bottom}" class="grid"/>')
        parts.append(f'<text x="{xx:.1f}" y="{height-bottom+28}" text-anchor="middle" class="label">{pct(tick)}</text>')
    for tick in [-0.03, -0.02, -0.01, 0.00, 0.01]:
        yy = y(tick)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-12}" y="{yy+4:.1f}" text-anchor="end" class="label">{pct(tick)}</text>')
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" class="axis"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" class="axis"/>')
    parts.append(f'<line x1="{left}" y1="{y(0):.1f}" x2="{width-right}" y2="{y(0):.1f}" stroke="#334155" stroke-width="1.4"/>')

    point_colors = ["#64748b", "#2563eb", "#d97706", "#0f766e", "#0891b2", "#dc2626"]
    for run, color in zip([RUNS[0], RUNS[1], RUNS[2], RUNS[5], RUNS[4], RUNS[3]], point_colors):
        mx = math_avg(run)
        gy = general_avg(run)
        radius = 7 + (run["size_k"] - 20) / 4
        xx, yy = x(mx), y(gy)
        parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{radius:.1f}" fill="{color}" fill-opacity="0.85" stroke="#ffffff" stroke-width="2"><title>{escape(run["short"])} math avg {pct(mx)}, general avg {pct(gy)}</title></circle>')
        parts.append(f'<text x="{xx+radius+6:.1f}" y="{yy+4:.1f}" class="label">{escape(run["short"])}</text>')

    parts.append(f'<text x="{left + plot_w/2:.1f}" y="{height-28}" text-anchor="middle" class="label">Average math delta: GSM8K, SVAMP, MATH500, holdout</text>')
    parts.append(f'<text x="24" y="{top + plot_h/2:.1f}" transform="rotate(-90 24 {top + plot_h/2:.1f})" text-anchor="middle" class="label">Average general delta: MMLU, ARC, HellaSwag</text>')
    return svg(width, height, "\n".join("  " + p for p in parts))


def composition_chart() -> str:
    width, height = 980, 430
    left, top = 60, 120
    bar_w, bar_h = 700, 56
    total = sum(count for _, count, _ in COMPOSITION)
    parts = [
        '<text x="36" y="38" class="title">Current 21,361-example training mix</text>',
        '<text x="36" y="60" class="subtitle">The GitHub-facing current dataset is a verified/repair mix, not a single raw corpus.</text>',
    ]
    x = left
    for label, count, color in COMPOSITION:
        w = bar_w * count / total
        parts.append(f'<rect x="{x:.1f}" y="{top}" width="{w:.1f}" height="{bar_h}" fill="{color}"><title>{escape(label)}: {count:,} examples</title></rect>')
        if w > 80:
            parts.append(f'<text x="{x + w/2:.1f}" y="{top + bar_h/2 + 5:.1f}" text-anchor="middle" font-size="12" font-weight="650" fill="#ffffff">{count:,}</text>')
        x += w
    parts.append(f'<rect x="{left}" y="{top}" width="{bar_w}" height="{bar_h}" fill="none" stroke="#1f2937" stroke-width="1.2"/>')

    legend_x, legend_y = left, top + 102
    for i, (label, count, color) in enumerate(COMPOSITION):
        row_y = legend_y + i * 34
        share = count / total * 100
        parts.append(f'<rect x="{legend_x}" y="{row_y-13}" width="16" height="16" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{legend_x+26}" y="{row_y}" class="label">{escape(label)}</text>')
        parts.append(f'<text x="{legend_x+360}" y="{row_y}" class="label">{count:,} examples</text>')
        parts.append(f'<text x="{legend_x+520}" y="{row_y}" class="label">{share:.1f}%</text>')
    parts.append(f'<text x="{left}" y="{height-32}" class="small">Source: docs/DATASET_LINEAGE.md</text>')
    return svg(width, height, "\n".join("  " + p for p in parts))


def main() -> None:
    write("dataset_size_vs_benchmarks.svg", line_chart())
    write("benchmark_delta_heatmap.svg", heatmap())
    write("math_vs_general_tradeoff.svg", tradeoff_scatter())
    write("current_dataset_composition.svg", composition_chart())
    print(f"Wrote SVG charts to {OUT}")


if __name__ == "__main__":
    main()
