"""Revision-checked source snapshots with query-time passage selection."""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from threading import Lock


class CapacityError(Exception):
    pass


class StaleRevision(Exception):
    pass


@dataclass(frozen=True)
class Evidence:
    revision: int
    text: str
    sources: tuple
    tokens: int
    partial: bool
    abstain: bool


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


class Memory:
    """UTF-8 JSON is the only persistent document store. Scratch space scales with input."""

    def __init__(self, max_bytes=2**20):
        if max_bytes < 6:
            raise ValueError("max_bytes")
        self.max_bytes = max_bytes
        self._lock = Lock()
        self._data = b"[0,{}]"

    @property
    def stored_bytes(self):
        return len(self._data)

    def snapshot(self):
        with self._lock:
            data = self._data
        return json.loads(data)

    def commit(self, expected_revision, changes):
        """Replace entire named sources, delete with None. Reject the whole batch on error."""
        with self._lock:
            revision, docs = json.loads(self._data)
            if revision != expected_revision:
                raise StaleRevision((expected_revision, revision))
            for key, value in changes.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("expected a nonempty document key")
                if value is None:
                    del docs[key]
                elif isinstance(value, str):
                    docs[key] = value
                else:
                    raise TypeError("source must be text")
            raw = json.dumps(
                [revision + 1, docs], ensure_ascii=False, separators=(",", ":")
            ).encode()
            if len(raw) > self.max_bytes:
                raise CapacityError((len(raw), self.max_bytes))
            self._data = raw
            return revision + 1

    def search(self, question, count, budget, *, revision=None, top_k=6):
        """BM25 over nonempty lines. A top match too large to include causes abstention."""
        rev, docs = self.snapshot()
        if revision is not None and rev != revision:
            raise StaleRevision((revision, rev))
        if top_k < 1 or budget < 1:
            raise ValueError("invalid selection limit")
        passages = [
            (key, n, line.strip())
            for key, doc in docs.items()
            for n, line in enumerate(doc.splitlines(), 1)
            if line.strip()
        ]
        counts = [Counter(words(line)) for _, _, line in passages]
        lengths = [sum(c.values()) for c in counts]
        avg = max(1.0, sum(lengths) / max(1, len(lengths)))
        query = sorted(set(words(question)))
        frequency = Counter(w for c in counts for w in c if w in query)
        weights = {w: math.log((len(counts) + 1) / (frequency[w] + 0.5)) for w in query}

        def score(i):
            norm = 1.2 * (0.25 + 0.75 * lengths[i] / avg)
            return sum(weights[w] * 2.2 * counts[i][w] / (counts[i][w] + norm) for w in query)

        ranked = sorted(((score(i), i) for i in range(len(counts))), reverse=True)
        chosen, body, size = [], "", 0
        for relevance, i in ranked:
            if relevance <= 0 or len(chosen) >= top_k:
                break
            key, line, content = passages[i]
            # Put the highest-scoring text closest to the question. Keep each line intact.
            candidate = content + "\n" + body
            new_size = count(candidate)
            if new_size > budget:
                if not chosen:
                    break
                continue
            body, size = candidate, new_size
            chosen.insert(0, (key, line))
        return Evidence(
            rev, body, tuple(chosen), size, len(chosen) < len(passages), not bool(chosen)
        )
