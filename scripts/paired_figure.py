"""Compare the two exact-match outcomes for every question in the 128K study."""

from collections import defaultdict

PROJECTS = {"django": "Django", "pytest": "pytest", "rich": "Rich"}

# Keys give (Mnemore correct, full context correct). The two disagreements
# have the largest markers so that the exceptions are easy to locate.
OUTCOMES = {
    (True, False): ("Mnemore only", "#5ce3bf", '<path d="M0 -16 16 0 0 16 -16 0Z"/>'),
    (False, True): (
        "Full context only",
        "#86bfff",
        '<rect x="-13" y="-13" width="26" height="26" rx="4"/>',
    ),
    (True, True): ("Both correct", "#91a9bc", '<circle r="8"/>'),
    (False, False): (
        "Both wrong",
        "#f1b99e",
        '<path d="M-8 -8 8 8M8 -8 -8 8" stroke="#f1b99e" stroke-width="4" stroke-linecap="round"/>',
    ),
}


def figure(data):
    """Return a self-contained SVG, with a text equivalent grouped by outcome."""
    outcomes = {}
    questions = defaultdict(list)
    for item in sorted(data["items"], key=lambda row: row["id"]):
        outputs = item["outputs"]
        key = outputs["windows"]["strict"], outputs["full"]["strict"]
        outcomes[item["id"]] = key
        questions[key].append(item["id"])
    if len(outcomes) != len(data["items"]) or len(outcomes) != 36:
        raise ValueError("Expected 36 unique question IDs")

    description = " ".join(
        f"{label} ({len(questions[key])}) — {', '.join(questions[key])}."
        for key, (label, _, _) in OUTCOMES.items()
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 998 292" width="998" height="292" '
        'role="img" aria-labelledby="paired-title paired-desc">',
        '<title id="paired-title">Mnemore and full context, exact matches by question</title>',
        f'<desc id="paired-desc">{description}</desc>',
        '<rect width="998" height="292" rx="20" fill="#101d29"/>',
        '<g font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">',
    ]
    for x, (key, (label, color, mark)) in zip((46, 298, 569, 800), OUTCOMES.items()):
        count = len(questions[key])
        parts += [
            f'<g transform="translate({x} 39)" fill="{color}">{mark}',
            f'<text x="25" y="8" font-size="20" fill="#edf4f9">'
            f'<tspan fill="{color}" font-size="27" font-weight="700">{count}</tspan>'
            f'<tspan dx="10">{label}</tspan></text></g>',
        ]
    parts += [
        '<path d="M30 77H968 M174 96V270" stroke="#344959"/>',
        '<g fill="#a9c3d1" font-weight="600">',
        '<text x="30" y="113" font-size="15" letter-spacing="1.5">PROJECT</text>',
    ]
    columns = [(f"{i + 1:02}", 214 + 66 * i) for i in range(12)]
    for number, x in columns:
        parts.append(f'<text x="{x}" y="113" font-size="18" text-anchor="middle">{number}</text>')
    parts.append("</g>")
    for row, (project, name) in enumerate(PROJECTS.items()):
        y = 150 + 52 * row
        prefix = project[0].upper()
        parts += [
            f'<text x="30" y="{y + 7}" font-size="21" fill="#edf4f9">{name}</text>',
            f'<text x="149" y="{y + 6}" font-size="17" fill="#a9c3d1" '
            f'text-anchor="end">({prefix})</text>',
        ]
        for number, x in columns:
            qid = prefix + number
            label, color, mark = OUTCOMES[outcomes[qid]]
            parts.append(
                f'<g transform="translate({x} {y})" fill="{color}">'
                f"<title>{qid} · {label}</title>{mark}</g>"
            )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"
