import hashlib

from experiments.paths import CACHE

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
UPSTREAM = "787f30969e7eaf6cddecbc3ec7710160b126ec58"
PROJECTS = {
    "django": ("django/django", "47fe39af56ecd0ad73b9c7562511015e96b91b80", "django/core"),
    "pytest": ("pytest-dev/pytest", "bfae4224fd554d3d7f2c277a4cc092b6ec6af3ae", "src/_pytest"),
    "rich": ("Textualize/rich", "494f83c923ca54ecc943bf5e60c0004e65fbb54e", "rich"),
}
LIMIT = 131072


def make_corpus(tok, project):
    root = CACHE / "repos" / project
    folder = root / PROJECTS[project][2]
    # Deterministic file order, independent of questions.
    files = [
        p.relative_to(root).as_posix()
        for d in ([folder, root / "django/utils"] if project == "django" else [folder])
        for p in d.rglob("*.py")
        if p.is_file()
        and not p.is_symlink()
        and p.name not in ("_emoji_codes.py", "_cell_widths.py", "_palettes.py", "_spinners.py")
    ]
    files.sort(key=lambda name: hashlib.sha256(name.encode()).hexdigest())
    text = ""
    starts = []
    unique = set()
    for name in files:
        body = (root / name).read_text(encoding="utf8")
        if not body.strip() or body in unique:
            continue
        unique.add(body)
        text += f"\n# File: {name}\n"
        starts.append((len(text), name, len(body)))
        text += body
    lex = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids = lex.input_ids[:LIMIT]
    assert len(ids) == LIMIT, (project, len(ids))
    trimmed = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    assert text.startswith(trimmed) and tok.encode(trimmed, add_special_tokens=False) == ids
    docs = {name: trimmed[pos : pos + length] for pos, name, length in starts if pos < len(trimmed)}
    import bisect

    locations = [a for a, z in lex.offset_mapping[:LIMIT]]
    offsets = {name: bisect.bisect_left(locations, pos) for pos, name, _ in starts if name in docs}
    return trimmed, ids, docs, offsets, hashlib.sha256(trimmed.encode()).hexdigest()


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CACHE / MODEL.split("/")[1], local_files_only=True)
    for project in PROJECTS:
        src, ids, docs, offsets, sha = make_corpus(tok, project)
        print(project, len(src.encode()), len(ids), len(docs), sha)
        print(
            " ".join(
                f"{name.split('/', 2)[-1] if project != 'rich' else name[5:]}:{n // 1000}"
                for name, n in offsets.items()
            )
        )
