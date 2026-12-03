import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cirlens.server.app import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client(toy_bundle, tmp_path_factory):
    app = create_app([str(toy_bundle.parent)], device="cpu",
                     reviews_path=str(tmp_path_factory.mktemp("rv") / "reviews.jsonl"))
    return TestClient(app)


def test_runs_and_summary(client):
    runs = client.get("/api/runs").json()["runs"]
    assert [r["id"] for r in runs] == ["toy_run"]
    s = client.get("/api/run/toy_run/summary", params={"k": 5}).json()
    assert s["k"] == 5 and s["images_found"]
    assert s["modality"]["n"] == 60
    assert sum(s["modality"]["counts"].values()) == 60
    assert {f["foil"] for f in s["foil_stats"]} == {"wrong_block", "no_edit"}
    assert client.get("/api/run/nope/summary").status_code == 404


def test_query_list_filters(client):
    all_q = client.get("/api/run/toy_run/queries").json()
    assert all_q["total"] == 60
    miss = client.get("/api/run/toy_run/queries", params={"outcome": "miss", "k": 1}).json()
    hit = client.get("/api/run/toy_run/queries", params={"outcome": "hit1"}).json()
    assert miss["total"] + hit["total"] == 60
    worst = client.get("/api/run/toy_run/queries", params={"sort": "rank_desc", "limit": 5}).json()["items"]
    assert [x["rank"] for x in worst] == sorted([x["rank"] for x in worst], reverse=True)
    tag = client.get("/api/run/toy_run/queries", params={"tag": "edited_block:top"}).json()
    assert 0 < tag["total"] < 60
    ids = client.get("/api/run/toy_run/queries", params={"ids_only": True}).json()
    assert len(ids["ids"]) == 60


def test_query_detail_and_image(client):
    d = client.get("/api/run/toy_run/query", params={"qid": "q0000"}).json()
    assert d["text"].startswith("make the")
    assert len(d["top"]) == 50 and d["targets"][0]["rank"] == d["rank"]
    assert {p["probe"] for p in d["probes"]} >= {"drop_text", "blank_image", "shuffle"}
    r = client.get(f"/api/run/toy_run/image/{d['reference']['idx']}", params={"s": "thumb"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert client.get("/api/run/toy_run/query", params={"qid": "missing"}).status_code == 404


def test_live_features(client):
    w = client.post("/api/run/toy_run/whatif", json={"qid": "q0000", "text": "make the top block red"}).json()
    assert len(w["top"]) == 20 and w["target"]["rank"] >= 1
    same = client.get("/api/run/toy_run/query", params={"qid": "q0000"}).json()
    w2 = client.post("/api/run/toy_run/whatif", json={"qid": "q0000", "text": same["text"]}).json()
    assert w2["target"]["rank"] == same["rank"]
    for side in ("reference", "target"):
        for method in ("gradcam", "occlusion"):
            e = client.post("/api/run/toy_run/explain", json={"qid": "q0000", "side": side, "method": method}).json()
            assert e["method"] == method and e["overlay"].startswith("data:image/png;base64,")
    words = client.post("/api/run/toy_run/words", json={"qid": "q0000"}).json()["words"]
    assert [x["word"] for x in words] == same["text"].split()


def test_reviews(client):
    r = client.post("/api/run/toy_run/review", json={"qid": "q0001", "label": "bad", "note": "wrong target"})
    assert r.status_code == 200
    d = client.get("/api/run/toy_run/query", params={"qid": "q0001"}).json()
    assert d["review"]["label"] == "bad"
    assert client.get("/api/run/toy_run/queries", params={"review": "bad"}).json()["total"] == 1
    assert client.post("/api/run/toy_run/review", json={"qid": "q0001", "label": "nope"}).status_code == 400
    client.post("/api/run/toy_run/review", json={"qid": "q0001", "label": "clear"})
    assert client.get("/api/run/toy_run/queries", params={"review": "bad"}).json()["total"] == 0
    export = client.get("/api/run/toy_run/reviews.jsonl")
    assert export.status_code == 200


def test_slices_and_facets(client):
    s = client.get("/api/run/toy_run/slices", params={"min_n": 5}).json()
    tags = {r["tag"] for r in s["rows"]}
    assert "edited_block:top" in tags and "text:color" in tags
    f = client.get("/api/run/toy_run/facets").json()
    assert "any_foil_wins" in f["flags"]


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "CIRLens" in r.text
    assert client.get("/static/app.js").status_code == 200
