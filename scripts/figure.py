"""Render the README figure from exact-match counts in the published scorecard."""

from html import escape

from experiments.paths import CHARTS, PROCESSED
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


if __name__ == "__main__":
    path = CHARTS / "accuracy.svg"
    path.write_text(figure(load(PROCESSED / "results.json")), encoding="utf-8")
