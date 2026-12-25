"""Query-only ranking of source neighborhoods, with references for auditing."""

import math
import re
from collections import Counter, defaultdict

from .memory import words


def terms(text):
    # Keep compound identifiers as well as their components.
    return set(words(text)) | {s.casefold() for s in re.findall(r"\b\w*_\w+\b", text)}


class Neighborhoods:
    def __init__(self, docs):
        self.files = {path: doc.splitlines() for path, doc in docs.items()}
        self.seeds = []
        self.df = Counter()
        self.defs = defaultdict(list)
        for path, lines in self.files.items():
            path_terms = terms(path)
            scopes = []
            for n, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                indent = len(line) - len(line.lstrip())
                while scopes and scopes[-1][0] >= indent:
                    scopes.pop()
                name = re.match(r"\s*(?:(?:async )?def |class )([\w]+)", line)
                const = re.match(r"\s*([A-Z][A-Z0-9_]+)\s*(?::.*)?=", line)
                if name:
                    scopes.append((indent, name[1]))
                if name or const:
                    self.defs[(name or const)[1]].append((path, n))
                local = terms(line)
                self.df.update(local)
                self.seeds.append(
                    (path, n, local, terms(" ".join(s[1] for s in scopes)), path_terms)
                )

    def search(self, query, count, budget):
        q = terms(query)
        weight = {w: math.log((len(self.seeds) + 1) / (self.df[w] + 1)) for w in q}

        def score(tokens):
            return sum(weight[w] for w in sorted(q.intersection(tokens)))

        ranks = [
            (score(t) + 0.56 * score(s - t) + 0.24 * score(p - t - s), path, n)
            for path, n, t, s, p in self.seeds
            if q.intersection(t)
        ]
        ranks.sort(reverse=True)
        selected, used, blocks = [], set(), []

        def add(path, n, before, after):
            if (path, n) in used:
                return False
            lines = self.files[path]
            lo, hi = max(1, n - before), min(len(lines), n + after)
            if sum((path, i) in used for i in range(lo, hi + 1)) > (hi - lo + 1) // 2:
                return False
            block = f"\n# File: {path} (line {lo})\n" + "\n".join(lines[lo - 1 : hi]) + "\n"
            candidate = block + "".join(reversed(blocks))
            if count(candidate) > budget:
                return False
            blocks.append(block)
            selected.append((path, lo, hi))
            used.update((path, i) for i in range(lo, hi + 1))
            return True

        # Expand high-ranked hits into one hop of referenced definitions.
        refs = []
        for _, path, n in ranks[:60]:
            if add(path, n, 5, 12):
                for i in range(max(1, n - 2), min(len(self.files[path]), n + 10) + 1):
                    for symbol in re.findall(r"\b[A-Za-z_]\w*\b", self.files[path][i - 1]):
                        if len(self.defs.get(symbol, ())) == 1:
                            other, at = self.defs[symbol][0]
                            if other != path:
                                refs.append((abs(i - n), other, at))
                if len(selected) >= 3:
                    break
        for _, path, n in sorted(set(refs))[:5]:
            add(path, n, 1, 12)
        for _, path, n in ranks[:50]:
            if len(blocks) >= 10:
                break
            add(path, n, 3, 7)
        return "".join(reversed(blocks)), list(reversed(selected))
