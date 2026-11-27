"""Translates Karpathy-split COCO captions into Kazakh with NLLB-200 and logs the length-ratio filter.

Needed if the corpus JSON was lost, and to create Kazakh references for the Karpathy val/test
images (used for external baselines, since our corpus contains only train + restval).

  python scripts/translate_nllb.py --karpathy dataset_coco.json --splits test --out coco_kazakh_karpathy_test.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm.utils import read_json, write_json  # noqa: E402


def translate(texts, model_name, batch_size, beams, cache_path):
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    text = Path(cache_path).read_text(encoding="utf-8") if os.path.exists(cache_path) else ""
    cache = {}
    for line in text.splitlines():
        try:
            src, hyp = json.loads(line)
            cache[src] = hyp
        except ValueError:
            pass  # line cut off by a disconnect; it is translated again
    # Length-sorted batches need far less padding.
    todo = sorted((t for t in dict.fromkeys(texts) if t not in cache), key=len)
    if todo:
        tok = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.bfloat16).cuda().eval()
        target = tok.convert_tokens_to_ids("kaz_Cyrl")
        with open(cache_path, "a", encoding="utf-8") as f:
            if text and not text.endswith("\n"):
                f.write("\n")
            for i in tqdm(range(0, len(todo), batch_size)):
                chunk = todo[i:i + batch_size]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
                with torch.no_grad():
                    out = model.generate(**enc, forced_bos_token_id=target, num_beams=beams, max_new_tokens=128)
                for src, hyp in zip(chunk, tok.batch_decode(out, skip_special_tokens=True)):
                    cache[src] = hyp
                    f.write(json.dumps([src, hyp], ensure_ascii=False) + "\n")
                f.flush()
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--karpathy", required=True, help="Karpathy dataset_coco.json")
    ap.add_argument("--splits", nargs="+", default=["train", "restval"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="facebook/nllb-200-3.3B")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--ratio-quantiles", type=float, nargs=2, default=[0.01, 0.99])
    args = ap.parse_args()

    images = [im for im in read_json(args.karpathy)["images"] if im["split"] in args.splits]
    english = [s["raw"].strip() for im in images for s in im["sentences"]]
    cache = translate(english, args.model, args.batch_size, args.beams, args.out + ".cache.jsonl")

    def ratio(e):
        return len(cache[e]) / max(len(e), 1)

    lo, hi = np.quantile([ratio(e) for e in english], args.ratio_quantiles)
    corpus, removed = [], 0
    for im in images:
        en, kk = [], []
        for s in im["sentences"]:
            e = s["raw"].strip()
            if lo <= ratio(e) <= hi:
                en.append(e)
                kk.append(cache[e])
            else:
                removed += 1
        corpus.append({"image_path": f"{im['filepath']}/{im['filename']}", "split": im["split"], "captions_en": en, "captions_kk": kk})
    write_json(corpus, args.out)
    write_json({"model": args.model, "beams": args.beams, "splits": args.splits, "images": len(corpus),
                "captions": len(english), "ratio_bounds": [float(lo), float(hi)], "captions_removed": removed,
                "images_without_captions": sum(not c["captions_kk"] for c in corpus)},
               args.out.rsplit(".", 1)[0] + "_stats.json")
    print(f"{len(corpus)} images, {removed} of {len(english)} captions removed by the length-ratio filter [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()
