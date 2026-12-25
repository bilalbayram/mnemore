"""Trace one published question through two of the retrieved source excerpts."""

from html import escape

from experiments.paths import DATASETS, RAW
from scripts.results import load


def figure(data):
    sample = load(DATASETS / "manifest.json")["projects"]["django"]
    case = next(c for c in data["items"] if c["id"] == "D10")
    rows = load(RAW / "local.json")["django"]["rows"]
    excerpts = next(r["windows"] for r in rows if r["id"] == case["id"])
    answer = case["outputs"]["windows"]["answer"]
    files = sorted(sample["file_starts"].items(), key=lambda pair: pair[1])
    colors = {"django/utils/html.py": "#5ce3bf", "django/utils/http.py": "#86bfff"}
    assert case["answer"] == answer == "2048"
    assert excerpts["tokens"] + 3 == case["outputs"]["windows"]["context_tokens"]

    def position(token):
        return 32 + 934 * token / sample["tokens"]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 998 366" width="998" height="366" role="img" aria-labelledby="title desc">',
        '<title id="title">Django D10 · Finding a URL length limit across two files</title>',
        '<desc id="desc">The bar marks the files in the Django sample in token order. '
        "A comparison in html.py uses MAX_URL_LENGTH. Its definition in http.py gives 2048. "
        f"Qwen3-4B answered {answer}.</desc>",
        '<rect width="998" height="366" rx="20" fill="#101d29"/>',
        '<g font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" fill="#edf4f9">',
        '<text x="32" y="44" font-weight="700" font-size="17" letter-spacing="1.5" fill="#5ce3bf">DJANGO  ·  D10</text>',
        '<text x="966" y="44" text-anchor="end" font-size="23" font-weight="600">How long can middle be in Urlizer.handle_word?</text>',
        f'<text x="32" y="87" font-size="18" fill="#b7ceda">{len(files)} files in the sample</text>',
        f'<text x="966" y="87" text-anchor="end" font-size="18" fill="#b7ceda">{sample["tokens"]:,} source tokens</text>',
        '<rect x="32" y="100" width="934" height="20" fill="#395165" rx="3"/>',
    ]
    # Each segment spans one file up to the start of the next file in the token stream.
    for (name, start), (_, end) in zip(files, files[1:] + [("", sample["tokens"])]):
        x, width = position(start), position(end) - position(start)
        fill = colors.get(name, "#395165")
        parts.append(
            f'<rect x="{x:.2f}" y="100" width="{width:.2f}" height="20" '
            f'fill="{fill}" stroke="#101d29" stroke-width="1.4"/>'
        )

    for i, ((path, color), src) in enumerate(zip(colors.items(), case["sources"])):
        filename, line = src["url"].rsplit("#L", 1)
        assert filename.endswith("/" + path)
        assert any(p == path and lo <= int(line) <= hi for p, lo, hi in excerpts["ranges"])
        x, mark = 32 + i * 496, position(src["approx_token"])
        label = ("Find the check", "Follow the definition")[i]
        parts.extend(
            [
                f'<path d="M{mark:.2f} 110 V130 Q{mark:.2f} 140 {mark - 10:.2f} 140 H{x + 229} Q{x + 219} 140 {x + 219} 150 V164" stroke="{color}" stroke-width="2" fill="none"/>',
                f'<circle cx="{mark:.2f}" cy="110" r="4" fill="#101d29" stroke="{color}" stroke-width="2"/>',
                f'<rect x="{x}" y="163" width="438" height="108" rx="10" fill="#192d3e"/>',
                f'<text x="{x + 18}" y="196" fill="{color}" font-size="19" font-weight="600">{label}</text>',
                f'<text x="{x + 420}" y="196" fill="#b7ceda" font-size="17" text-anchor="end">{escape(path.split("/")[-1])} · L{line}</text>',
            ]
        )
    parts.extend(
        [
            '<g font-family="SFMono-Regular, Consolas, Liberation Mono, monospace" font-size="21">',
            '<text x="50" y="241">len(middle) &lt;= <tspan fill="#5ce3bf">MAX_URL_LENGTH</tspan></text>',
            '<text x="546" y="241"><tspan fill="#5ce3bf">MAX_URL_LENGTH</tspan> = <tspan fill="#86bfff">2048</tspan></text></g>',
            '<path d="M483 218 h30 m-9 -9 9 9 -9 9" stroke="#b7ceda" stroke-width="2.5" fill="none"/>',
            '<g font-size="22" font-weight="500">',
            f'<text x="32" y="330">{len(excerpts["ranges"])} excerpts ({excerpts["tokens"]:,} tokens) + question</text>',
            '<text x="642" y="330" text-anchor="middle">Qwen3-4B</text>',
            f'<text x="966" y="331" text-anchor="end" font-size="32" font-weight="700" fill="#86bfff">{answer}</text></g>',
            '<path d="M476 323 h68 m-9 -9 9 9 -9 9 M740 323 h105 m-9 -9 9 9 -9 9" stroke="#91aebe" stroke-width="2" fill="none"/>',
            "</g></svg>",
        ]
    )
    return "\n".join(parts) + "\n"
