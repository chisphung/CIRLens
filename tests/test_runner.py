import json

import numpy as np
import pytest

from cirlens.analysis.bundle import Bundle, is_bundle


def _brute_force_ranks(b: Bundle):
    """Rank every query against its gallery with plain numpy."""
    G = b.embeddings["gallery"].astype(np.float32)
    Q = b.embeddings["queries"].astype(np.float32)
    index = {img["id"]: i for i, img in enumerate(b.images)}
    gallery = [np.array(g) for g in b.partitions["gallery"]]
    exclude = b.meta["dataset"]["exclude_reference"]
    ranks = []
    for i, q in enumerate(b.queries):
        gi = gallery[b.arrays["partition"][i]]
        s = G[gi] @ Q[i]
        if exclude:
            s[gi == index[q["reference"]]] = -np.inf
        best = None
        for t in q["targets"]:
            st = s[np.where(gi == index[t])[0][0]]
            r = int((s > st).sum()) + 1
            best = r if best is None else min(best, r)
        ranks.append(best)
    return np.array(ranks)


def test_bundle_files(toy_bundle):
    assert is_bundle(toy_bundle)
    for f in ("meta.json", "images.json", "partitions.json", "queries.jsonl", "results.npz", "embeddings.npz"):
        assert (toy_bundle / f).exists(), f
    meta = json.loads((toy_bundle / "meta.json").read_text())
    assert meta["n_queries"] == 60 and meta["model"]["name"] == "toy"
    assert set(meta["probes"]) >= {"drop_text", "blank_image", "shuffle", "additivity", "neighbors", "foils"}
    assert "R@1" in meta["metrics"]["macro"]


def test_ranks_match_brute_force(toy_bundle):
    b = Bundle(toy_bundle)
    expected = _brute_force_ranks(b)
    got = b.arrays["target_rank"]
    # embeddings are stored in float16, so allow a one-place difference from rounding ties
    assert np.abs(got - expected).max() <= 1
    assert (got == expected).mean() > 0.95


def test_topk_is_sorted_and_contains_target_when_ranked_high(toy_bundle):
    b = Bundle(toy_bundle)
    A = b.arrays
    assert np.all(np.diff(A["topk_score"], axis=1) <= 1e-6)
    index = {img["id"]: i for i, img in enumerate(b.images)}
    for i, q in enumerate(b.queries):
        r = A["target_rank"][i]
        if r <= A["topk_idx"].shape[1]:
            assert index[q["targets"][0]] == A["topk_idx"][i, r - 1]


def test_additivity_shares_sum_to_one(toy_bundle):
    A = Bundle(toy_bundle).arrays
    total = A["add_share_ref"] + A["add_share_text"] + A["add_share_int"]
    ok = np.isfinite(total)
    assert ok.sum() >= 58
    assert np.allclose(total[ok], 1.0, atol=1e-4)


def test_foils_and_margin(toy_bundle):
    A = Bundle(toy_bundle).arrays
    assert np.isfinite(A["foil_wrong_block_score"]).all()
    # the reference is in the gallery, so the no_edit foil score equals the reference's score
    assert np.isfinite(A["foil_no_edit_score"]).all()
    won = A["margin"] > 0
    assert np.array_equal(won, A["target_rank"] == 1)


def test_exclude_reference(toy_data, tmp_path):
    from cirlens.analysis.runner import run
    from cirlens.registry import get_dataset, get_model

    cfg = json.loads((toy_data / "dataset.json").read_text())
    data = tmp_path / "data"
    data.mkdir()
    (data / "queries.jsonl").write_text((toy_data / "queries.jsonl").read_text())
    (data / "images").symlink_to(toy_data / "images")
    cfg["exclude_reference"] = True
    (data / "dataset.json").write_text(json.dumps(cfg))
    ds = get_dataset("jsonl")(data)
    out = run(ds, get_model("toy")(), tmp_path / "run", batch_size=16, num_workers=0,
              probes=("drop_text",), log=lambda *_: None)
    b = Bundle(out)
    index = {img["id"]: i for i, img in enumerate(b.images)}
    refs = np.array([index[q["reference"]] for q in b.queries])
    assert not (b.arrays["topk_idx"] == refs[:, None]).any()
    assert np.array_equal(b.arrays["target_rank"], _brute_force_ranks(b)) or \
        np.abs(b.arrays["target_rank"] - _brute_force_ranks(b)).max() <= 1


def test_unknown_probe_is_rejected(toy_data):
    from cirlens.analysis.runner import run
    from cirlens.registry import get_dataset, get_model

    with pytest.raises(ValueError, match="unknown probes"):
        run(get_dataset("jsonl")(toy_data), get_model("toy")(), "unused", probes=("nope",))
