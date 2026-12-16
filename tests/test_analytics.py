"""Phase 3 analytics: serial vs parallel equivalence, partitioning, I/O. Offline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from analytics import minhash, pagerank, tfidf
from analytics.corpus import Corpus, generate_corpus, generate_graph
from analytics.shared import SCHEMES, SharedTexts, WorkerPool, imbalance, make_tasks


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return generate_corpus(300, seed=7)


@pytest.fixture(scope="module")
def pool(corpus):
    shared = SharedTexts(corpus.texts)
    with WorkerPool(3, shared) as p:
        yield p
    shared.close()


# -- partitioning -----------------------------------------------------------


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("n,p", [(0, 3), (1, 4), (10, 3), (101, 8)])
def test_partitions_cover_every_id_once(scheme, n, p):
    tasks = make_tasks(n, p, scheme)
    flat = np.concatenate(tasks) if tasks else np.zeros(0)
    assert sorted(flat.tolist()) == list(range(n))
    if scheme != "dynamic":
        assert len(tasks) <= p


def test_imbalance_metric():
    assert imbalance({"a": 1.0, "b": 1.0}, 2) == 0.0
    assert imbalance({"a": 3.0, "b": 1.0}, 2) == pytest.approx(0.5)
    assert imbalance({"a": 2.0}, 2) == pytest.approx(1.0)  # an idle worker counts as 0


def test_shared_texts_roundtrip_unicode():
    texts = ["héllo wörld", "", "plain", "日本語"]
    shared = SharedTexts(texts)
    try:
        assert [shared.view[i] for i in range(4)] == texts
    finally:
        shared.close()


# -- corpus -----------------------------------------------------------------


def test_generator_is_seeded_and_has_near_duplicates(corpus):
    again = generate_corpus(300, seed=7)
    assert again.texts == corpus.texts and np.array_equal(again.src, corpus.src)
    assert generate_corpus(300, seed=8).texts != corpus.texts
    assert not np.any(corpus.src == corpus.dst)
    assert len(minhash.dedup_serial(corpus.texts, corpus.n).clusters) > 0


def test_sqlite_roundtrip(tmp_path, corpus):
    db = tmp_path / "corpus.db"
    corpus.save_db(db)
    back = Corpus.load_db(db)
    assert back.texts == corpus.texts and back.urls == corpus.urls
    assert sorted(zip(back.src.tolist(), back.dst.tolist())) == sorted(zip(corpus.src.tolist(), corpus.dst.tolist()))


def test_pages_jsonl_loader_maps_internal_links(tmp_path):
    pages = [
        {"url": "http://a/", "final_url": "http://a/", "text": "alpha beta", "links": ["http://b/", "http://x/", "http://a/"]},
        {"url": "http://b", "final_url": "http://b/", "text": "beta gamma", "links": ["http://a/"]},
        {"url": "http://c/", "final_url": "http://c/", "text": "", "links": ["http://a/"]},
    ]
    path = tmp_path / "pages.jsonl"
    path.write_text("\n".join(json.dumps(p) for p in pages) + "\n", encoding="utf-8")
    c = Corpus.from_pages_jsonl(path)
    assert c.urls == ["http://a/", "http://b/"]
    assert sorted(zip(c.src.tolist(), c.dst.tolist())) == [(0, 1), (1, 0)]


# -- MinHash / LSH ------------------------------------------------------------


def test_minhash_finds_planted_near_duplicate():
    base = " ".join(f"w{i}" for i in range(300))
    near = base.replace("w150", "zz")
    other = " ".join(f"v{i}" for i in range(300))
    result = minhash.dedup_serial([base, other, near, ""], 4)
    assert result.clusters == [[0, 2]]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_minhash_parallel_equals_serial(pool, corpus, scheme):
    serial = minhash.dedup_serial(corpus.texts, corpus.n)
    par = minhash.dedup_parallel(pool, corpus.n, scheme)
    assert par.clusters == serial.clusters and par.candidates == serial.candidates
    assert par.imbalance >= 0.0


# -- TF-IDF -------------------------------------------------------------------


def test_tfidf_search_ranks_exact_match_first():
    texts = ["red apple pie", "green apple", "blue sky", "red red red car"]
    ix = tfidf.build_serial(texts, 4)
    assert ix.search("red apple", 2)[0][0] == 0
    assert ix.search("unknownword") == []
    assert ix.terms["sky"][0] == pytest.approx(np.log(4))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_tfidf_parallel_equals_serial(pool, corpus, scheme):
    serial = tfidf.build_serial(corpus.texts, corpus.n)
    par = tfidf.build_parallel(pool, corpus.n, scheme)
    assert tfidf.compare_indexes(serial, par) == []
    words = corpus.texts[5].split()[:3]
    for q in (" ".join(words), words[0], "nonexistent"):
        assert tfidf.same_results(serial.search(q, 10), par.search(q, 10))


# -- PageRank -----------------------------------------------------------------


def test_pagerank_small_known_graph():
    # 0 -> 1, 1 -> 2, 2 -> 0, 3 dangling, 3 <- 0
    g = pagerank.Graph.from_edges(4, np.array([0, 1, 2, 0], np.int32), np.array([1, 2, 0, 3], np.int32))
    r = pagerank.pagerank_serial(g, tol=1e-14, max_iter=1000)
    assert r.ranks.sum() == pytest.approx(1.0, abs=1e-12)
    # Reference: dense power iteration with explicit dangling redistribution.
    n, d = 4, 0.85
    m = np.zeros((n, n))
    for s, t in [(0, 1), (1, 2), (2, 0), (0, 3)]:
        m[t, s] = 0.5 if s == 0 else 1.0
    m[:, 3] = 1.0 / n
    x = np.full(n, 1 / n)
    for _ in range(1000):
        x = (1 - d) / n + d * m @ x
    assert np.allclose(r.ranks, x, atol=1e-12)


@pytest.mark.parametrize("partition", pagerank.PARTITIONS)
@pytest.mark.parametrize("p", [1, 3, 5])
def test_pagerank_parallel_within_1e9_of_serial(partition, p):
    n = 2_000
    src, dst = generate_graph(n, seed=3)
    g = pagerank.Graph.from_edges(n, src, dst)
    serial = pagerank.pagerank_serial(g)
    par = pagerank.pagerank_parallel(g, p, partition)
    assert par.iterations == serial.iterations
    assert np.abs(par.ranks - serial.ranks).max() <= 1e-9
    assert par.sync_s >= 0 and par.compute_s > 0 and len(par.per_worker) == p
    assert sum(w["rows"] for w in par.per_worker) == n


def test_pagerank_nnz_partition_balances_edges():
    n = 5_000
    src, dst = generate_graph(n, seed=1)
    g = pagerank.Graph.from_edges(n, src, dst)
    def edge_spread(parts):
        e = [int(g.indptr[hi] - g.indptr[lo]) for lo, hi in parts]
        return max(e) / (sum(e) / len(e))
    assert edge_spread(pagerank.split_rows(g, 4, "nnz")) < edge_spread(pagerank.split_rows(g, 4, "rows"))


# -- CLI and bench ------------------------------------------------------------


def test_cli_runs_each_task(tmp_path, capsys):
    from analytics.__main__ import main

    db = tmp_path / "c.db"
    generate_corpus(120, seed=2).save_db(db)
    assert main(["dedup", "--db", str(db), "--workers", "2"]) == 0
    assert main(["pagerank", "--db", str(db), "--workers", "2", "--top", "3"]) == 0
    assert main(["search", "kaloka", "--db", str(db)]) == 0
    assert "iterations" in capsys.readouterr().out


def test_bench_writes_verified_rows_and_plots(tmp_path):
    from analytics.bench import main

    out = tmp_path / "a"
    assert main(["--sizes", "tiny", "--workers", "1", "2", "--reps", "1", "--out", str(out)]) == 0
    with (out / "raw_runs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    # per suite: seq + 3 variants at p=1 and p=2 (pagerank: 2 partitions)
    assert len(rows) == (1 + 3 + 3) * 2 + (1 + 2 + 2)
    assert all(r["verified"].startswith("PASS") for r in rows)
    assert (out / "summary.csv").exists() and (out / "plots" / "pagerank_nnz_speedup.png").exists()
    assert main(["--sizes", "tiny", "--workers", "1", "2", "--reps", "1", "--out", str(out)]) == 2
    assert main(["--sizes", "tiny", "--workers", "1", "2", "--reps", "1", "--out", str(out), "--resume"]) == 0
    with (out / "raw_runs.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == len(rows)
