"""Metric checks against hand-computed and published values. Run: python tests/test_metrics.py (or pytest)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm import metrics as M  # noqa: E402
from kazvlm.data import make_split  # noqa: E402


def test_bleu_identity_and_brevity():
    ref = "бір бала футбол доппен ойнайды"
    assert math.isclose(M.bleu_from_stats([M.bleu_stats(ref, [ref])]), 1.0)
    hyp = "бір бала футбол доппен ойнайды"
    long_ref = "бір кішкентай бала футбол доппен далада ойнайды"
    stats = M.bleu_stats(hyp, [long_ref])
    assert stats[8:] == [5, 7]
    assert M.bleu_from_stats([M.bleu_stats("а б в г", ["а б в г д е ж з"])]) == math.exp(1 - 8 / 4)


def test_bleu_clipping_and_closest_length():
    stats = M.bleu_stats("ит ит ит ит", ["ит жүгіреді", "үлкен ит ит"])
    assert stats[0] == 2 and stats[4] == 4
    assert stats[9] == 3


def test_rouge_l_cyrillic_coco_definition():
    assert math.isclose(M.rouge_l("Ит шөпте жүгіреді", ["ит шөпте жүгіреді"]), 1.0)
    p, r, beta = 2 / 3, 2 / 4, 1.2
    expected = (1 + beta ** 2) * p * r / (r + beta ** 2 * p)
    assert math.isclose(M.rouge_l("ит шөпте ұйықтайды", ["ит үлкен шөпте жатыр"]), expected)
    assert M.rouge_l("", ["ит"]) == 0.0


def test_cider_d_orders_captions():
    refs = [["ит шөпте жүгіреді", "шөптегі ит", "ит жүгіріп жүр"],
            ["үстелде алма тұр", "қызыл алма үстелде", "алмалар үстелде"],
            ["бала доп ойнайды", "бала футбол ойнайды", "кішкентай бала доп теуіп жүр"]]
    good = M.cider_d(["ит шөпте жүгіреді", "үстелде алма тұр", "бала доп ойнайды"], refs)
    bad = M.cider_d(["үстелде алма тұр", "бала доп ойнайды", "ит шөпте жүгіреді"], refs)
    assert (good > bad).all() and (bad == 0).all()


def test_krippendorff_published_example():
    # Krippendorff (2011), "Computing Krippendorff's alpha-reliability", 4 observers x 12 units.
    units = [[1, 1, None, 1], [2, 2, 3, 2], [3, 3, 3, 3], [3, 3, 3, 3], [2, 2, 2, 2], [1, 2, 3, 4],
             [4, 4, 4, 4], [1, 1, 2, 1], [2, 2, 2, 2], [None, 5, 5, 5], [None, None, 1, 1], [None, 3, None, None]]
    assert round(M.krippendorff_alpha(units, "nominal"), 3) == 0.743
    assert round(M.krippendorff_alpha(units, "interval"), 3) == 0.849
    assert math.isnan(M.krippendorff_alpha([[4, 4], [4, 4]]))


def test_bootstrap_weights_and_p_value():
    w = M.bootstrap_weights(50, 200, seed=3)
    assert w.shape == (200, 50) and (w.sum(axis=1) == 50).all()
    values = np.arange(50, dtype=float)
    lo, hi = M.mean_ci(values)
    assert lo < values.mean() < hi
    assert M.paired_p_value(np.full(100, 0.3)) == 0.0
    assert M.paired_p_value(np.r_[np.ones(50), -np.ones(50)]) == 1.0


def test_diagnostics():
    d = M.diagnostics(["Әрине, суретте ит бар?", "ит ит шөпте", "Бала доп ойнайды"], [["ит шөпте"]] * 3)
    assert math.isclose(d["dialogue_style_pct"], 100 / 3)
    assert math.isclose(d["repetition_pct"], 100 / 3)


def test_split_is_disjoint_and_stable():
    entries = [{"image_path": f"{i}.jpg"} for i in range(1000)]
    a, b = make_split(entries), make_split(list(reversed(entries)))
    assert a == b
    assert (len(a["train"]), len(a["val"]), len(a["test"])) == (900, 50, 50)
    assert not set(a["train"]) & set(a["test"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
