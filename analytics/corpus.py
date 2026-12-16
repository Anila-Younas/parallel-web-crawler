"""Corpus model, loaders (pages.jsonl, SQLite corpus.db) and seeded generators.

A corpus is a list of documents (url, text) plus a directed link graph given
as two int32 edge arrays (src, dst) over document ids 0..n-1.

``generate_corpus`` writes documents in "crawl order": hosts occupy
contiguous id blocks and each host has its own document-length scale, so a
static contiguous split of the ids is load-imbalanced on purpose (that is
what the static vs cyclic vs dynamic partitioning experiment measures).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Document counts for the analytics input sizes (A3 requirement: small/medium/large).
CORPUS_PRESETS: dict[str, int] = {"tiny": 400, "small": 5_000, "medium": 20_000, "large": 50_000}
# Node counts for the PageRank graphs. The corpus link graph of 50k docs is too
# small for PageRank to be worth parallelizing, so PageRank is also measured on
# larger generated graphs with the same degree model.
GRAPH_PRESETS: dict[str, int] = {"tiny": 3_000, "small": 200_000, "medium": 800_000, "large": 2_000_000}

_SYLLABLES = ("ka", "lo", "mi", "ra", "tu", "ne", "si", "po", "de", "va", "zu", "he", "bo", "fi", "gu", "ja")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _word(i: int) -> str:
    i += len(_SYLLABLES)  # at least two syllables
    parts = []
    while i:
        i, r = divmod(i, len(_SYLLABLES))
        parts.append(_SYLLABLES[r])
    return "".join(reversed(parts))


@dataclass
class Corpus:
    urls: list[str]
    texts: list[str]
    src: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    dst: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))

    @property
    def n(self) -> int:
        return len(self.texts)

    # -- SQLite ------------------------------------------------------------
    def save_db(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path)
        try:
            con.executescript(
                "DROP TABLE IF EXISTS docs; DROP TABLE IF EXISTS links;"
                "CREATE TABLE docs (id INTEGER PRIMARY KEY, url TEXT NOT NULL, text TEXT NOT NULL);"
                "CREATE TABLE links (src INTEGER NOT NULL, dst INTEGER NOT NULL);"
            )
            con.executemany("INSERT INTO docs VALUES (?, ?, ?)", zip(range(self.n), self.urls, self.texts))
            con.executemany("INSERT INTO links VALUES (?, ?)", zip(self.src.tolist(), self.dst.tolist()))
            con.commit()
        finally:
            con.close()

    @classmethod
    def load_db(cls, path: str | Path) -> "Corpus":
        con = sqlite3.connect(Path(path))
        try:
            rows = con.execute("SELECT id, url, text FROM docs ORDER BY id").fetchall()
            links = np.array(con.execute("SELECT src, dst FROM links").fetchall(), dtype=np.int32).reshape(-1, 2)
        finally:
            con.close()
        if [r[0] for r in rows] != list(range(len(rows))):
            raise ValueError("docs.id must be 0..n-1")
        return cls([r[1] for r in rows], [r[2] for r in rows], links[:, 0].copy(), links[:, 1].copy())

    # -- crawler output ----------------------------------------------------
    @classmethod
    def from_pages_jsonl(cls, path: str | Path) -> "Corpus":
        """Build a corpus from the crawler's pages.jsonl (pages with text only)."""
        records = []
        with Path(path).open(encoding="utf-8-sig") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("text"):
                    records.append(rec)
        urls = [r.get("final_url") or r["url"] for r in records]
        ids: dict[str, int] = {}
        for i, r in enumerate(records):
            for key in (r.get("url"), r.get("final_url")):
                if key:
                    ids.setdefault(key, i)
        edges = {
            (i, ids[link])
            for i, r in enumerate(records)
            for link in r.get("links") or ()
            if link in ids and ids[link] != i
        }
        e = np.array(sorted(edges), dtype=np.int32).reshape(-1, 2)
        return cls(urls, [r["text"] for r in records], e[:, 0].copy(), e[:, 1].copy())


def _dedupe_edges(src: np.ndarray, dst: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    keep = src != dst
    key = np.unique(src[keep].astype(np.int64) * n + dst[keep])
    return (key // n).astype(np.int32), (key % n).astype(np.int32)


def generate_graph(n: int, seed: int = 440, mean_out_degree: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Directed graph with geometric out-degree (zeros = dangling nodes) and
    in-degree skewed toward low ids (target = n * u**2)."""
    rng = np.random.default_rng([seed, n, 1])
    outdeg = rng.geometric(1.0 / (mean_out_degree + 1.0), size=n) - 1
    src = np.repeat(np.arange(n, dtype=np.int64), outdeg)
    dst = np.minimum((n * rng.random(src.size) ** 2).astype(np.int64), n - 1)
    return _dedupe_edges(src, dst, n)


def generate_corpus(
    n_docs: int,
    seed: int = 440,
    *,
    vocab: int = 20_000,
    mean_words: int = 200,
    n_hosts: int = 8,
    near_dup_fraction: float = 0.05,
    mutation_rate: float = 0.03,
    mean_out_degree: float = 8.0,
) -> Corpus:
    rng = np.random.default_rng([seed, n_docs])
    words = [_word(i) for i in range(vocab)]
    probs = 1.0 / np.arange(1, vocab + 1) ** 1.07
    probs /= probs.sum()
    host_scale = np.exp(rng.normal(0.0, 0.6, n_hosts))
    host_of = np.minimum(np.arange(n_docs) * n_hosts // max(n_docs, 1), n_hosts - 1)
    lengths = np.clip(
        rng.lognormal(math.log(mean_words), 0.7, n_docs) * host_scale[host_of], 20, 5_000
    ).astype(int)
    tokens: list[np.ndarray] = []
    for i in range(n_docs):
        if i > 10 and rng.random() < near_dup_fraction:
            toks = tokens[int(rng.integers(0, i))].copy()
            k = max(1, int(len(toks) * mutation_rate))
            toks[rng.choice(len(toks), size=k, replace=False)] = rng.choice(vocab, size=k, p=probs)
        else:
            toks = rng.choice(vocab, size=int(lengths[i]), p=probs).astype(np.int32)
        tokens.append(toks)
    texts = [" ".join(words[t] for t in toks.tolist()) for toks in tokens]
    urls = [f"https://host{host_of[i]}.example/doc/{i}" for i in range(n_docs)]
    src, dst = generate_graph(n_docs, seed, mean_out_degree)
    return Corpus(urls, texts, src, dst)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an analytics corpus.db.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="Seeded synthetic corpus.")
    g.add_argument("--docs", default="small", help="Preset name (%s) or a document count." % ", ".join(CORPUS_PRESETS))
    g.add_argument("--seed", type=int, default=440)
    g.add_argument("--out", default="corpus.db")
    i = sub.add_parser("import", help="Import the crawler's pages.jsonl.")
    i.add_argument("jsonl")
    i.add_argument("--out", default="corpus.db")
    args = parser.parse_args(argv)
    if args.cmd == "generate":
        n = CORPUS_PRESETS.get(args.docs) or int(args.docs)
        corpus = generate_corpus(n, args.seed)
    else:
        corpus = Corpus.from_pages_jsonl(args.jsonl)
    corpus.save_db(args.out)
    print(f"wrote {args.out}: {corpus.n} docs, {corpus.src.size} links")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
