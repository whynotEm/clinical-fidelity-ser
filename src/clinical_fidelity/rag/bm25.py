"""Auditable lexical BM25 retrieval over fixed, source-attributed paraphrases."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+")
FORBIDDEN_KEYS = {"sample_id", "case_id", "reference_class", "patient_id", "pathology"}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def tokens(value: str) -> list[str]:
    return TOKEN_RE.findall(value.lower())


def load_kb(path: Path) -> dict[str, Any]:
    """Reject altered or case-derived corpora before any model invocation."""
    kb = json.loads(path.read_text(encoding="utf-8"))
    sources = kb["sources"]
    passages = kb["passages"]
    source_ids = {row["source_id"] for row in sources}
    passage_ids = {row["passage_id"] for row in passages}
    if (
        not 4 <= len(sources) <= 8
        or len(source_ids) != len(sources)
        or len(passage_ids) != len(passages)
        or not passages
        or any(row["source_id"] not in source_ids for row in passages)
        or any(key in kb for key in FORBIDDEN_KEYS)
    ):
        raise ValueError("KB source, passage or isolation check failed")
    for row in passages:
        if not 40 <= len(row["text"]) <= 800 or any(key in row for key in FORBIDDEN_KEYS):
            raise ValueError("KB passage text or metadata invalid")
        if row.get("sha256") != sha256_text(row["text"]):
            raise ValueError(f"KB passage hash changed: {row['passage_id']}")
    for row in sources:
        if any(key in row for key in FORBIDDEN_KEYS) or not all(
            row.get(key) for key in ("title", "authors", "url", "version", "use_terms")
        ):
            raise ValueError("KB source provenance incomplete")
    return kb


class BM25:
    """Deterministic BM25 (k1=1.2, b=0.75); positive-score matches only."""

    def __init__(self, passages: list[dict[str, Any]], k1: float = 1.2, b: float = 0.75):
        if not passages or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("invalid BM25 corpus or parameters")
        self.passages = passages
        self.k1 = k1
        self.b = b
        self.counts = [Counter(tokens(row["text"])) for row in passages]
        self.lengths = [sum(counts.values()) for counts in self.counts]
        self.average_length = sum(self.lengths) / len(passages)
        self.df = Counter(term for counts in self.counts for term in counts)

    def rank(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        terms = set(tokens(query))
        results = []
        total = len(self.passages)
        for passage, counts, length in zip(self.passages, self.counts, self.lengths, strict=True):
            score = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                idf = math.log1p((total - self.df[term] + 0.5) / (self.df[term] + 0.5))
                score += (
                    idf
                    * frequency
                    * (self.k1 + 1)
                    / (frequency + self.k1 * (1 - self.b + self.b * length / self.average_length))
                )
            if score > 0:
                results.append({"passage_id": passage["passage_id"], "score": score})
        return sorted(results, key=lambda row: (-row["score"], row["passage_id"]))[:top_k]


def retrieve(kb: dict[str, Any], queries: list[str]) -> dict[str, Any]:
    settings = kb["retrieval"]
    if len(queries) > settings["max_queries"] or any(
        not isinstance(query, str) or len(query) > 240 for query in queries
    ):
        raise ValueError("queries exceed fixed retrieval limits")
    index = BM25(kb["passages"], settings["k1"], settings["b"])
    passages = {row["passage_id"]: row for row in kb["passages"]}
    per_query = []
    evidence = []
    seen = set()
    length = 0
    for query in queries:
        ranked = index.rank(query, settings["top_k_per_query"])
        per_query.append({"query": query, "hits": ranked})
        for hit in ranked:
            passage = passages[hit["passage_id"]]
            passage_id = passage["passage_id"]
            snippet = f"[{passage_id}|{passage['source_id']}] {passage['text']}"
            if passage_id in seen or length + len(snippet) > settings["max_evidence_chars"]:
                continue
            evidence.append({**hit, **passage})
            seen.add(passage_id)
            length += len(snippet)
    text = (
        "\n".join(f"[{row['passage_id']}|{row['source_id']}] {row['text']}" for row in evidence)
        if evidence
        else "NO_RELEVANT_EVIDENCE"
    )
    return {"queries": per_query, "evidence": evidence, "evidence_text": text}
