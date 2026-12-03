import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
TOY_MODEL = str(ROOT / "tests" / "toy_model.py")


@pytest.fixture(scope="session")
def toy_data(tmp_path_factory):
    from toy_dataset import make

    return make(tmp_path_factory.mktemp("toy") / "data", n_queries=60)


@pytest.fixture(scope="session")
def toy_bundle(toy_data, tmp_path_factory):
    """A bundle computed with the toy model on the toy dataset."""
    from cirlens.analysis.runner import run
    from cirlens.registry import get_dataset, get_model, load_plugin

    load_plugin(TOY_MODEL)
    ds = get_dataset("jsonl")(toy_data)
    model = get_model("toy")(device="cpu")
    out = tmp_path_factory.mktemp("runs") / "toy_run"
    run(ds, model, out, model_spec={"name": "toy", "args": {}, "plugins": [TOY_MODEL]},
        batch_size=16, num_workers=0, log=lambda *_: None)
    return out
