"""Native-speaker check of the NLLB translations.

make:    python scripts/translation_qa.py make --corpus CORPUS --split SPLIT --n 200 --out translation_qa
analyze: python scripts/translation_qa.py analyze --sheets rater1.csv rater2.csv
"""
import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm.data import load_corpus, select  # noqa: E402
from kazvlm.metrics import krippendorff_alpha, mean_ci  # noqa: E402
from kazvlm.utils import read_json, read_rating_sheet, to_number, write_json, write_rating_sheet  # noqa: E402

COLUMNS = ["item_id", "english", "kazakh", "adequacy_1to5", "fluency_1to5", "critical_error_0or1", "comment"]
FIELDS = (("adequacy_1to5", "interval", 1), ("fluency_1to5", "interval", 1), ("critical_error_0or1", "nominal", 100))
INSTRUCTIONS = """Проверка машинного перевода подписей (английский -> казахский)

- adequacy_1to5: насколько полно и верно передан смысл английского предложения (1 = смысл потерян, 5 = полностью);
- fluency_1to5: естественность казахского предложения (1 = бессвязно, 5 = естественно);
- critical_error_0or1: 1, если перепутан объект, число, действие или осталось непереведённое слово;
- comment: по желанию.
"""


def make(args):
    entries = load_corpus(args.corpus)
    if args.split:
        entries = select(entries, read_json(args.split)["test"])
    rng = random.Random(args.seed)
    rows = []
    for k, e in enumerate(rng.sample(entries, min(args.n, len(entries)))):
        j = rng.randrange(min(len(e["captions_en"]), len(e["captions_kk"])))
        rows.append({"item_id": f"{k:04d}", "english": e["captions_en"][j].strip(), "kazakh": e["captions_kk"][j].strip()})
    os.makedirs(args.out, exist_ok=True)
    write_rating_sheet(os.path.join(args.out, "sheet_template.csv"), COLUMNS, rows)
    Path(args.out, "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    print(f"{len(rows)} caption pairs written")


def analyze(args):
    sheets = [read_rating_sheet(p) for p in args.sheets]
    ids = sorted(set().union(*sheets))
    out = {}
    for field, level, scale in FIELDS:
        units = [[to_number(s.get(i, {}).get(field)) for s in sheets] for i in ids]
        means = [np.mean(given) for given in ([v for v in u if v is not None] for u in units) if given]
        lo, hi = mean_ci(means)
        out[field] = {"mean": float(np.mean(means)) * scale, "ci_low": lo * scale, "ci_high": hi * scale,
                      "krippendorff_alpha": krippendorff_alpha(units, level), "items": len(means)}
    write_json(out, args.out)
    for field, r in out.items():
        print(f"{field:22s} {r['mean']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]  alpha={r['krippendorff_alpha']:.3f}  n={r['items']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--corpus", required=True)
    m.add_argument("--split", help="sample from the test part of this split")
    m.add_argument("--n", type=int, default=200)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", required=True)
    m.set_defaults(func=make)
    a = sub.add_parser("analyze")
    a.add_argument("--sheets", nargs="+", required=True)
    a.add_argument("--out", default="translation_qa_results.json")
    a.set_defaults(func=analyze)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
