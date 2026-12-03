import math

import numpy as np
from pytest import approx

from cirlens.analysis import metrics, stats


def test_recall():
    ranks = np.array([1, 3, 12, -1])
    assert metrics.recall_at(ranks, 1) == approx(100 / 3)
    assert metrics.recall_at(ranks, 10) == approx(200 / 3)
    assert math.isnan(metrics.recall_at(np.array([-1, -1]), 5))


def test_average_precision_matches_circo_definition():
    # ground truths at ranks 1 and 3 out of 2 ground truths: (1/1 + 2/3) / 2
    assert abs(metrics.ap_at([1, 3], 5) - (1 + 2 / 3) / 2) < 1e-9
    # only hits within k count; the denominator is min(k, number of ground truths)
    assert abs(metrics.ap_at([2, 40], 5) - (1 / 2) / 2) < 1e-9
    assert metrics.ap_at([30], 5) == 0.0


def test_summarize_macro_and_micro():
    ranks = np.array([1, 20, 1, 1])
    parts = np.array([0, 0, 1, 1])
    s = metrics.summarize("recall", [1, 10], ranks, [[r] for r in ranks], parts, ["a", "b"])
    assert s["partitions"]["a"]["R@1"] == 50 and s["partitions"]["b"]["R@1"] == 100
    assert s["macro"]["R@1"] == 75 and s["micro"]["R@1"] == 75


def test_modality_categories():
    A = {
        "target_rank": np.array([1, 1, 1, 1, 50, 50]),
        "probe_drop_text_rank": np.array([50, 1, 50, 1, 1, 50]),
        "probe_blank_image_rank": np.array([50, 50, 1, 1, 50, 50]),
    }
    cat = stats.modality(A, 10).tolist()
    assert cat == ["needs_both", "image_alone", "text_alone", "either_alone", "miss_ablation_hits", "miss"]


def test_agreement_kappa():
    a = np.array([1, 1, 50, 50])
    b = np.array([1, 50, 1, 50])
    ag = stats.agreement(a, b, 10)
    assert (ag["both"], ag["a_only"], ag["b_only"], ag["neither"]) == (1, 1, 1, 1)
    assert abs(ag["kappa"]) < 1e-9
