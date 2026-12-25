"""Build the figures from the published 128K study."""

from html import escape

from experiments.paths import CHARTS, PROCESSED
from scripts import paired_figure, trace_figure
from scripts.results import load

NAMES = {
    "windows": "Mnemore",
    "full": "Full context",
    "matched": "BM25 · matched budget",
    "lines": "BM25 · six lines",
    "closed": "No source",
    "tail": "Source tail",
    "cls": "Hybrid CLS-v2¹",
}


def figure(data):
    scores = data["groups"]["all"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 998 446" width="998" height="446" role="img" aria-labelledby="title desc">',
        '<title id="title">Exact matches on the same 36 code questions</title>',
        '<desc id="desc">Each bar shows correct answers. The last column gives mean tokens before the question.</desc>',
        '<rect width="998" height="446" rx="20" fill="#101d29"/>',
        '<g font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">',
        '<g fill="#a9c3d1" font-size="15" font-weight="600" letter-spacing="1.5">',
        '<text x="30" y="39">METHOD</text>',
        '<text x="303" y="39">EXACT MATCHES</text>',
        '<text x="966" y="39" text-anchor="end">MEAN TOKENS</text></g>',
        '<path d="M30 58 H968 M30 386 H968" stroke="#344959"/>',
    ]
    for i, (key, name) in enumerate(NAMES.items()):
        row = scores[key]
        top = 78 + 44 * i
        bar = 417 * row["correct"] / row["n"]
        fill = "#5ce3bf" if key == "windows" else "#86bfff" if key == "full" else "#87a0b8"
        text = "#78efd2" if key == "windows" else "#edf4f9"
        parts += [
            f'<rect x="303" y="{top}" width="417" height="16" rx="4" fill="#263947"/>',
            f'<rect x="303" y="{top}" width="{bar:.2f}" height="16" rx="4" fill="{fill}"/>',
            f'<g fill="{text}" font-size="21" font-weight="{650 if i == 0 else 450}">',
            f'<text x="30" y="{top + 15}">{escape(name)}</text>',
            f'<text x="812" y="{top + 15}" text-anchor="end">{row["correct"]}/{row["n"]}</text>',
            f'<text x="966" y="{top + 15}" text-anchor="end">{row["mean_tokens"]:,.0f}</text></g>',
        ]
    parts += [
        '<text x="30" y="422" font-size="16" fill="#b7ceda">¹ CLS flagged all 36 questions. We scored its answers before fallback.</text>',
        "</g></svg>",
    ]
    return "\n".join(parts) + "\n"


def memory_figure(data):
    """Compare two quantities on separate, zero-based scales."""
    fields = {}
    for method in ("windows", "full"):
        mean = data["groups"]["all"][method]["mean_tokens"]
        peak = max(p[method]["peak_bytes"] for p in data["timing"].values()) / (2**30)
        fields[method] = [mean, peak]
    ratios = [a / b for a, b in zip(fields["windows"], fields["full"])]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 998 234" width="998" height="234" role="img" aria-labelledby="title desc">',
        '<title id="title">Mean context length and peak GPU allocation on the NVIDIA L4</title>',
        f'<desc id="desc">With Mnemore, Qwen used {ratios[0]:.2%} of the full context length and {ratios[1]:.1%} of its peak GPU allocation. The chart excludes host memory.</desc>',
        '<rect width="998" height="234" rx="20" fill="#101d29"/>',
        '<g font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" fill="#edf4f9">',
        '<g fill="#a9c3d1" font-size="15" font-weight="600" letter-spacing="1.4">',
        '<text x="30" y="39">NVIDIA L4</text>',
        '<text x="215" y="39">MEAN CONTEXT TOKENS</text>',
        '<text x="606" y="39">PEAK GPU ALLOCATION</text></g>',
        '<path d="M30 57 H968 M30 167 H968 M586 21 V214" stroke="#344959"/>',
    ]
    for i, (method, name, color) in enumerate(
        [("windows", "Mnemore", "#5ce3bf"), ("full", "Full context", "#86bfff")]
    ):
        y = 79 + 48 * i
        parts.append(
            f'<text x="30" y="{y + 15}" font-size="21" fill="{color}" font-weight="600">{name}</text>'
        )
        for col, x in enumerate([215, 606]):
            value = fields[method][col]
            text = f"{value:,.0f}" if col == 0 else f"{value:.2f} GiB"
            extent = 235 if col == 0 else 224
            width = extent * value / fields["full"][col]
            label = (558, 968)[col]
            parts.extend(
                [
                    f'<rect x="{x}" y="{y}" width="{extent}" height="16" rx="3" fill="#263947"/>',
                    f'<rect x="{x}" y="{y}" width="{width:.2f}" height="16" rx="{min(3, width / 2):.2f}" fill="{color}"/>',
                    f'<text x="{label}" y="{y + 15}" font-size="21" text-anchor="end">{text}</text>',
                ]
            )
    parts.extend(
        [
            '<text x="30" y="208" font-size="19" fill="#b7ceda">Mnemore as a share of full context</text>',
            f'<text x="558" y="209" font-size="27" font-weight="600" text-anchor="end" fill="#5ce3bf">{ratios[0]:.2%}</text>',
            f'<text x="968" y="209" font-size="27" font-weight="600" text-anchor="end" fill="#5ce3bf">{ratios[1]:.1%}</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def figures(data):
    return {
        "accuracy.svg": figure(data),
        "memory.svg": memory_figure(data),
        "d10.svg": trace_figure.figure(data),
        "paired.svg": paired_figure.figure(data),
    }


if __name__ == "__main__":
    for name, svg in figures(load(PROCESSED / "results.json")).items():
        (CHARTS / name).write_text(svg, encoding="utf-8")
