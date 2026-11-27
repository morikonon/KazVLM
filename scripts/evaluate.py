"""Scores prediction files on their shared images: bootstrap 95% CIs, paired tests, mean ± std over seeds.

  python scripts/evaluate.py --pred A_seed0=preds/A_seed0.jsonl --pred C_seed0=preds/C_seed0.jsonl --out results
"""
import argparse
import csv
import itertools
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm import metrics as M  # noqa: E402
from kazvlm.utils import parse_named, read_jsonl, write_json  # noqa: E402

ORDER = ["BLEU-4", "chrF++", "ROUGE-L", "CIDEr-D", "METEOR", "BERTScore-F1"]
RANDOM_PAIR = "random-pair reference point"


def load(paths):
    preds = {name: {r["image_path"]: r for r in read_jsonl(path)} for name, path in paths.items()}
    common = sorted(set.intersection(*map(set, preds.values())))
    for name, p in preds.items():
        if len(p) != len(common):
            print(f"note: {name} has {len(p)} images; the {len(common)} shared ones are used")
    return preds, common


def per_image_scores(hyps, refs, skip, bert_model):
    scores = {
        "BLEU-4": np.array([M.bleu_stats(h, r) for h, r in zip(hyps, refs)], dtype=float),
        "ROUGE-L": np.array([M.rouge_l(h, r) for h, r in zip(hyps, refs)]),
        "CIDEr-D": M.cider_d(hyps, refs),
    }
    if "chrf" not in skip:
        scores["chrF++"] = M.chrf_pp(hyps, refs)
    if "meteor" not in skip:
        scores["METEOR"] = M.meteor(hyps, refs)
    if "bertscore" not in skip:
        scores["BERTScore-F1"] = M.bertscore_f1(hyps, refs, bert_model)
    return scores


def corpus_values(metric, per_image, weights):
    """Corpus score for every row of image weights (a row of ones gives the point estimate)."""
    totals = weights @ per_image
    if metric == "BLEU-4":
        return np.array([M.bleu_from_totals(t) for t in totals])
    return totals / weights.sum(axis=1)


def legacy_scores(hyps, one_ref):
    """First-version protocol: Hugging Face evaluate, one random reference per image, BERTScore lang=kk."""
    # This file is itself named evaluate.py: hide its folder so the Hugging Face package is imported.
    here = str(Path(__file__).resolve().parent)
    saved = sys.path[:]
    sys.path[:] = [p for p in sys.path if str(Path(p or ".").resolve()) != here]
    sys.modules.pop("evaluate", None)
    try:
        import evaluate
    finally:
        sys.path[:] = saved

    refs = [r[0] for r in one_ref]
    bs = evaluate.load("bertscore").compute(predictions=hyps, references=refs, lang="kk")
    return {
        "BLEU (evaluate)": evaluate.load("bleu").compute(predictions=hyps, references=one_ref)["bleu"],
        "METEOR (evaluate)": evaluate.load("meteor").compute(predictions=hyps, references=refs)["meteor"],
        "BERTScore-F1 (evaluate, lang=kk)": float(np.mean(bs["f1"])),
    }


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def markdown(results, diag, names, header):
    present = [m for m in ORDER if any(r["metric"] == m for r in results)]
    lookup = {(r["model"], r["metric"]): r for r in results}
    lines = [header, "", "| Model | " + " | ".join(present) + " |", "|---" * (len(present) + 1) + "|"]
    for name in [*names, RANDOM_PAIR]:
        cells = []
        for m in present:
            r = lookup.get((name, m))
            if r is None:
                cells.append("–")
            elif r["ci_low"] is None:
                cells.append(f"{r['value']:.4f}")
            else:
                cells.append(f"{r['value']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")
        if any(c != "–" for c in cells):
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    cols = list(next(iter(diag.values())))
    lines += ["", "| Model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(f"{d[c]:.3f}" for c in cols) + " |" for name, d in diag.items()]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True, help="NAME=predictions.jsonl (repeat); NAME_seedK runs are grouped")
    ap.add_argument("--out", required=True)
    ap.add_argument("--refs", default="all", choices=["all", "one"], help="'one' = one random reference per image")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--bertscore-model", default="xlm-roberta-large")
    ap.add_argument("--skip", default="", help="comma list of: bertscore,meteor,chrf")
    ap.add_argument("--legacy", action="store_true", help="also compute the first-version evaluate() numbers")
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(",")))
    os.makedirs(args.out, exist_ok=True)

    preds, images = load(parse_named(args.pred))
    first = next(iter(preds.values()))
    all_refs = [first[i]["references"] for i in images]
    one_ref = [[random.Random(f"ref-{i}").choice(r)] for i, r in zip(images, all_refs)]
    refs = all_refs if args.refs == "all" else one_ref
    weights = M.bootstrap_weights(len(images), args.resamples)
    ones = np.ones((1, len(images)))

    scores, boot, results, diag = {}, {}, [], {}
    for name, p in preds.items():
        hyps = [p[i]["prediction"] for i in images]
        scores[name] = per_image_scores(hyps, refs, skip, args.bertscore_model)
        diag[name] = M.diagnostics(hyps, refs)
        if args.legacy:
            diag[name].update(legacy_scores(hyps, one_ref))
        boot[name] = {}
        for metric, arr in scores[name].items():
            boot[name][metric] = corpus_values(metric, arr, weights)
            lo, hi = M.ci(boot[name][metric])
            results.append({"model": name, "metric": metric, "value": float(corpus_values(metric, arr, ones)[0]),
                            "ci_low": lo, "ci_high": hi})

    if "bertscore" not in skip and len(images) > 1:
        shift = int(np.random.default_rng(1).integers(1, len(images)))
        other = [refs[(j + shift) % len(images)][0] for j in range(len(images))]
        results.append({"model": RANDOM_PAIR, "metric": "BERTScore-F1", "ci_low": None, "ci_high": None,
                        "value": float(M.bertscore_f1(other, refs, args.bertscore_model).mean())})

    value = {(r["model"], r["metric"]): r["value"] for r in results}
    paired = [{"model_a": a, "model_b": b, "metric": m, "diff": value[a, m] - value[b, m],
               "p_value": M.paired_p_value(boot[a][m] - boot[b][m])}
              for a, b in itertools.combinations(preds, 2) for m in scores[a]]

    groups = defaultdict(list)
    for r in results:
        if r["model"] in preds:
            groups[r["model"].split("_seed")[0], r["metric"]].append(r["value"])
    seeds = [{"group": g, "metric": m, "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else None,
              "runs": len(v)} for (g, m), v in groups.items()]

    write_csv(os.path.join(args.out, "results.csv"), results)
    write_csv(os.path.join(args.out, "paired_tests.csv"), paired)
    write_csv(os.path.join(args.out, "seeds_summary.csv"), seeds)
    write_json({"images": len(images), "refs": args.refs, "bertscore_model": args.bertscore_model,
                "resamples": args.resamples, "diagnostics": diag}, os.path.join(args.out, "summary.json"))
    for name in preds:
        cols = {k: v for k, v in scores[name].items() if k != "BLEU-4"}
        with open(os.path.join(args.out, f"per_image_{name}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "prediction", *cols])
            w.writerows([img, preds[name][img]["prediction"], *(cols[k][j] for k in cols)] for j, img in enumerate(images))

    header = f"Images: {len(images)}; references per image: {args.refs}; bootstrap resamples: {args.resamples}"
    report = markdown(results, diag, list(preds), header)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
