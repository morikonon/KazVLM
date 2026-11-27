"""Zero-shot captions from Qolda (issai/Qolda, InternVL3.5-based) with plain transformers.

Preprocessing and chat follow the InternVL3.5 "inference with transformers" guide (dynamic 448px tiles,
max 12 + thumbnail, ImageNet normalisation); thinking is switched off as on the model card. Used instead of lmdeploy, whose recent
releases fail to load Qolda's config. Resumable: images already in --out are skipped.

  python baselines/qolda_hf.py --corpus KARPATHY_TEST_JSON --images IMG_ROOT --out preds_ktest/qolda.jsonl
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm.data import load_corpus, select  # noqa: E402
from kazvlm.inference import clean_caption  # noqa: E402
from kazvlm.utils import append_jsonl, read_json, read_jsonl  # noqa: E402

PROMPT = "Суретті бір қысқа сөйлеммен қазақ тілінде сипатта."
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_transform(size):
    mean, std = np.array(MEAN, dtype=np.float32), np.array(STD, dtype=np.float32)

    def transform(img):
        arr = np.asarray(img.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
        return torch.from_numpy(((arr - mean) / std).transpose(2, 0, 1).copy())
    return transform


def closest_ratio(aspect, ratios, width, height, size):
    best_diff, best = float("inf"), (1, 1)
    for ratio in ratios:
        diff = abs(aspect - ratio[0] / ratio[1])
        if diff < best_diff:
            best_diff, best = diff, ratio
        elif diff == best_diff and width * height > 0.5 * size * size * ratio[0] * ratio[1]:
            best = ratio
    return best


def dynamic_tiles(image, size=448, max_num=12):
    width, height = image.size
    ratios = sorted({(i, j) for n in range(1, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
                     if 1 <= i * j <= max_num}, key=lambda r: r[0] * r[1])
    cols, rows = closest_ratio(width / height, ratios, width, height, size)
    resized = image.resize((size * cols, size * rows))
    tiles = [resized.crop(((k % cols) * size, (k // cols) * size, (k % cols + 1) * size, (k // cols + 1) * size))
             for k in range(cols * rows)]
    if len(tiles) != 1:
        tiles.append(image.resize((size, size)))
    return tiles


def batch_chat_no_thinking(model, tokenizer, pixel_values, num_patches_list, question, gen):
    """model.batch_chat with the Qwen3 enable_thinking=False prefix (an empty think block), as in Qolda's chat template."""
    get_conv_template = sys.modules[type(model).__module__].get_conv_template
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    queries = []
    for num_patches in num_patches_list:
        template = get_conv_template(model.template)
        template.system_message = model.system_message
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        image_tokens = "<img>" + "<IMG_CONTEXT>" * model.num_image_token * num_patches + "</img>"
        queries.append(template.get_prompt().replace("<image>", image_tokens, 1) + "<think>\n\n</think>\n\n")
    tokenizer.padding_side = "left"
    inputs = tokenizer(queries, return_tensors="pt", padding=True)
    sep = template.sep.strip()
    out = model.generate(pixel_values=pixel_values, input_ids=inputs["input_ids"].to(model.device),
                         attention_mask=inputs["attention_mask"].to(model.device),
                         eos_token_id=tokenizer.convert_tokens_to_ids(sep), **gen)
    return [r.split(sep)[0].strip() for r in tokenizer.batch_decode(out, skip_special_tokens=True)]


def load_pixels(path, transform, max_num):
    with Image.open(path) as image:
        tiles = dynamic_tiles(image.convert("RGB"), max_num=max_num)
    return torch.stack([transform(t) for t in tiles])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--split", help="split JSON; omit to caption every corpus entry")
    ap.add_argument("--subset", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="issai/Qolda")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-tiles", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    from tqdm.auto import tqdm
    from transformers import AutoModel, AutoTokenizer

    entries = load_corpus(args.corpus)
    if args.split:
        entries = select(entries, read_json(args.split)[args.subset])
    done = {r["image_path"] for r in read_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [e for e in entries if e["image_path"] not in done]

    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                      use_flash_attn=False, trust_remote_code=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)
    gen = dict(max_new_tokens=args.max_tokens, do_sample=False)
    transform = build_transform(model.config.force_image_size)
    question = "<image>\n" + args.prompt

    for start in tqdm(range(0, len(todo), args.batch_size)):
        batch = todo[start:start + args.batch_size]
        pixels = [load_pixels(os.path.join(args.images, e["image_path"]), transform, args.max_tiles) for e in batch]
        with torch.inference_mode():
            answers = batch_chat_no_thinking(model, tokenizer, torch.cat(pixels).to(torch.bfloat16).cuda(),
                                             [p.size(0) for p in pixels], question, gen)
        rows = []
        for e, raw in zip(batch, answers):
            text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
            rows.append({"image_path": e["image_path"], "prediction": clean_caption(text), "raw": raw,
                         "references": e["captions_kk"]})
        append_jsonl(rows, args.out)
    print(f"{len(todo)} captioned")


if __name__ == "__main__":
    main()
