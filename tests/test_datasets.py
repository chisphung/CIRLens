import json

import pytest

from cirlens.registry import get_dataset


def test_jsonl_toy(toy_data):
    ds = get_dataset("jsonl")(toy_data)
    qs = ds.queries()
    assert len(qs) == 60
    assert ds.partitions()[0].name == "all"
    assert len(ds.partitions()[0].gallery) == 64  # from dataset.json
    assert set(qs[0].foils) == {"wrong_block", "no_edit"}
    assert ds.check() == []
    assert ds.image_path(qs[0].reference).exists()


def test_jsonl_defaults_and_split(tmp_path):
    rows = [
        {"reference": "a.png", "text": "x", "target": "b.png", "split": "val"},
        {"reference": "b.png", "text": "y", "targets": ["c.png"], "split": "test", "partition": "p2"},
    ]
    (tmp_path / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    ds = get_dataset("jsonl")(tmp_path, split="val")
    assert [q.id for q in ds.queries()] == ["1"]
    assert ds.partitions()[0].gallery == ["a.png", "b.png"]
    all_ds = get_dataset("jsonl")(tmp_path)
    assert {p.name for p in all_ds.partitions()} == {"all", "p2"}


def test_jsonl_reports_bad_lines(tmp_path):
    (tmp_path / "queries.jsonl").write_text('{"reference": "a.png"}\n')
    with pytest.raises(ValueError, match="missing 'text'"):
        get_dataset("jsonl")(tmp_path).queries()


def test_fashioniq_layout(tmp_path):
    (tmp_path / "captions").mkdir()
    (tmp_path / "image_splits").mkdir()
    (tmp_path / "captions" / "cap.dress.val.json").write_text(json.dumps(
        [{"target": "T1", "candidate": "C1", "captions": ["is shiny and silver.", " fit and flare"]}]))
    (tmp_path / "image_splits" / "split.dress.val.json").write_text(json.dumps(["T1", "C1", "X"]))
    ds = get_dataset("fashioniq")(tmp_path, split="val", categories="dress")
    q = ds.queries()[0]
    assert q.text == "Is shiny and silver and fit and flare"  # CLIP4Cir's join
    assert q.targets == ["T1"] and q.partition == "dress" and q.meta["category"] == "dress"
    assert ds.partitions()[0].gallery == ["T1", "C1", "X"]


def test_cirr_layout(tmp_path):
    ann = tmp_path / "cirr"
    (ann / "captions").mkdir(parents=True)
    (ann / "image_splits").mkdir()
    (ann / "captions" / "cap.rc2.val.json").write_text(json.dumps([{
        "pairid": 7, "reference": "dev-1-img0", "target_hard": "dev-2-img1", "target_soft": {"dev-2-img1": 1.0},
        "caption": "show three bottles", "img_set": {"id": 3, "members": ["dev-1-img0", "dev-2-img1", "dev-3-img0"]}}]))
    (ann / "image_splits" / "split.rc2.val.json").write_text(json.dumps(
        {"dev-1-img0": "./dev/dev-1-img0.png", "dev-2-img1": "./dev/dev-2-img1.png", "dev-3-img0": "./dev/dev-3-img0.png"}))
    ds = get_dataset("cirr")(tmp_path, split="val")
    q = ds.queries()[0]
    assert (q.id, q.reference, q.targets, q.group[2]) == ("7", "dev-1-img0", ["dev-2-img1"], "dev-3-img0")
    assert ds.exclude_reference
    assert ds.image_path("dev-1-img0") == (tmp_path / "dev" / "dev-1-img0.png").resolve()


def test_circo_needs_images(tmp_path):
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "val.json").write_text(json.dumps([{
        "id": 0, "reference_img_id": 5, "relative_caption": "has two people", "gt_img_ids": [9, 11],
        "shared_concept": "x", "semantic_aspects": ["cardinality"]}]))
    ds = get_dataset("circo")(tmp_path)
    with pytest.raises(FileNotFoundError, match="COCO 2017 unlabeled"):
        ds.queries()
    img_dir = tmp_path / "COCO2017_unlabeled" / "unlabeled2017"
    img_dir.mkdir(parents=True)
    for i in (5, 9, 11):
        (img_dir / f"{i:012d}.jpg").write_bytes(b"")
    ds = get_dataset("circo")(tmp_path)
    q = ds.queries()[0]
    assert q.targets == ["9", "11"] and ds.metric == "map"
    assert ds.partitions()[0].gallery == ["11", "5", "9"]
