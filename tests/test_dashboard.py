"""Dashboard API and event bridge (offline: local synthetic site)."""

from __future__ import annotations

import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from dashboard.app import EventBridge, app  # noqa: E402


def test_bridge_fans_out_and_drops_when_full() -> None:
    b = EventBridge(maxsize=2)
    q1, q2 = b.add(), b.add()
    for i in range(3):
        b.publish({"i": i})
    assert q1.qsize() == 2 and q2.qsize() == 2 and b.dropped == 2
    b.remove(q1)
    q2.get_nowait(); q2.get_nowait()
    b.publish({"i": 9})
    assert q1.qsize() == 2 and q2.get_nowait() == {"i": 9}


def test_crawl_then_pages_and_results() -> None:
    c = TestClient(app)
    assert c.get("/").status_code == 200
    assert "tiny" in c.get("/api/presets").json()
    assert c.post("/api/crawl", json={"size": "nope"}).status_code == 400
    r = c.post("/api/crawl", json={"size": "tiny", "workers": 2, "parse_mode": "thread", "parse_workers": 2, "route": "adaptive"})
    assert r.status_code == 200
    deadline = time.time() + 60
    while c.get("/api/status").json()["running"] and time.time() < deadline:
        time.sleep(0.2)
    st = c.get("/api/status").json()
    assert not st["running"] and st["summary"]["pages"] > 0
    pages = c.get("/api/pages").json()
    assert len(pages) == st["summary"]["pages"] and all(p["route"] for p in pages if p["status"] == 200)
    files = c.get("/api/results").json()
    if files:
        assert isinstance(c.get("/api/results/" + files[0]).json(), list)
    assert c.get("/api/results/README.md").status_code == 404
    assert c.get("/api/results/results/../requirements.txt").status_code == 404


def test_graph_endpoint_after_crawl() -> None:
    c = TestClient(app)
    if not c.get("/api/pages").json():
        c.post("/api/crawl", json={"size": "tiny", "workers": 2})
        deadline = time.time() + 60
        while c.get("/api/status").json()["running"] and time.time() < deadline:
            time.sleep(0.2)
    g = c.get("/api/graph").json()
    assert g["total_nodes"] > 0 and g["total_edges"] > 0 and g["nodes"]
    assert abs(sum(n["rank"] for n in c.get("/api/graph?limit=100000").json()["nodes"]) - 1.0) < 1e-6
    assert isinstance(g["duplicates"], list)
