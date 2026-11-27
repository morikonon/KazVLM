"""Blind human evaluation of captions (adequacy, fluency, hallucination).

make:    python scripts/human_eval.py make --pred A=a.jsonl --pred C=c.jsonl --images IMG_ROOT --n 100 --out human_eval
analyze: python scripts/human_eval.py analyze --key human_eval/key.json --sheets rater1.csv rater2.csv
"""
import argparse
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm.metrics import krippendorff_alpha, mean_ci  # noqa: E402
from kazvlm.utils import parse_named, read_json, read_jsonl, read_rating_sheet, to_number, write_json, write_rating_sheet  # noqa: E402

COLUMNS = ["item_id", "image_file", "caption", "adequacy_1to5", "fluency_1to5", "hallucination_0or1", "comment"]
FIELDS = (("adequacy_1to5", "interval", 1), ("fluency_1to5", "interval", 1), ("hallucination_0or1", "nominal", 100))
INSTRUCTIONS = """Оценка подписей к изображениям (казахский язык)

Для каждой строки откройте изображение (папка images/) и оцените подпись:
- adequacy_1to5: насколько верно подпись описывает главное содержание изображения
  (1 = совсем неверно, 3 = частично верно, 5 = полностью верно);
- fluency_1to5: грамматичность и естественность казахского текста, независимо от изображения
  (1 = бессвязно, 3 = понятно, но с ошибками, 5 = естественно);
- hallucination_0or1: 1, если подпись называет объект, человека или признак, которого нет на изображении;
- comment: по желанию.
Модели скрыты, порядок строк случайный. Не обсуждайте оценки с другими оценщиками.
"""


def make(args):
    preds = {name: {r["image_path"]: r for r in read_jsonl(p)} for name, p in parse_named(args.pred).items()}
    common = sorted(set.intersection(*map(set, preds.values())))
    rng = random.Random(args.seed)
    chosen = rng.sample(common, min(args.n, len(common)))
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    items = []
    for k, img in enumerate(chosen):
        file = f"img_{k:03d}{os.path.splitext(img)[1]}"
        shutil.copy(os.path.join(args.images, img), os.path.join(args.out, "images", file))
        items += [{"image_file": file, "caption": p[img]["prediction"], "model": name, "image_path": img} for name, p in preds.items()]
    rng.shuffle(items)
    rows, key = [], {}
    for k, it in enumerate(items):
        item_id = f"{k:04d}"
        key[item_id] = {"model": it["model"], "image_path": it["image_path"]}
        rows.append({"item_id": item_id, "image_file": it["image_file"], "caption": it["caption"]})
    write_rating_sheet(os.path.join(args.out, "sheet_template.csv"), COLUMNS, rows)
    write_json(key, os.path.join(args.out, "key.json"))
    Path(args.out, "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    print(f"{len(rows)} rows for {len(chosen)} images; give each rater a copy of sheet_template.csv and the images/ folder")


def analyze(args):
    key = read_json(args.key)
    sheets = [read_rating_sheet(p) for p in args.sheets]
    out = {}
    for field, level, scale in FIELDS:
        units, per_model = [], defaultdict(list)
        for item_id, info in key.items():
            ratings = [to_number(s.get(item_id, {}).get(field)) for s in sheets]
            units.append(ratings)
            given = [r for r in ratings if r is not None]
            if given:
                per_model[info["model"]].append(np.mean(given))
        models = {}
        for model, vals in per_model.items():
            lo, hi = mean_ci(vals)
            models[model] = {"mean": float(np.mean(vals)) * scale, "ci_low": lo * scale, "ci_high": hi * scale, "items": len(vals)}
        out[field] = {"krippendorff_alpha": krippendorff_alpha(units, level), "models": models}
    write_json(out, args.out)
    for field, res in out.items():
        print(f"\n{field}  (Krippendorff alpha = {res['krippendorff_alpha']:.3f})")
        for model, r in sorted(res["models"].items()):
            print(f"  {model:15s} {r['mean']:.2f}  [{r['ci_low']:.2f}, {r['ci_high']:.2f}]  n={r['items']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--pred", action="append", required=True)
    m.add_argument("--images", required=True)
    m.add_argument("--n", type=int, default=100)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", required=True)
    m.set_defaults(func=make)
    a = sub.add_parser("analyze")
    a.add_argument("--key", required=True)
    a.add_argument("--sheets", nargs="+", required=True)
    a.add_argument("--out", default="human_eval_results.json")
    a.set_defaults(func=analyze)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
