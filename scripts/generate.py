"""Generates captions with a trained run. The connector and the LoRA adapter are loaded
from the same checkpoint folder, and each run is decoded in a fresh process."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm.config import Config  # noqa: E402
from kazvlm.data import load_corpus, select  # noqa: E402
from kazvlm.inference import generate_captions  # noqa: E402
from kazvlm.model import load_pretrained, load_run  # noqa: E402
from kazvlm.utils import append_jsonl, read_json, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder created by train.py")
    ap.add_argument("--checkpoint", default="best", choices=["best", "final"])
    ap.add_argument("--images", help="image root for --corpus entries")
    ap.add_argument("--corpus", help="corpus JSON with references")
    ap.add_argument("--split", help="split JSON; used with --subset")
    ap.add_argument("--subset", default="test", help="split part, or 'all' to caption every corpus entry")
    ap.add_argument("--image-dir", help="caption every .jpg/.png in this folder instead (qualitative examples)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    if not args.image_dir and not (args.corpus and args.images):
        ap.error("give --image-dir, or --corpus with --images")
    if args.subset != "all" and not args.image_dir and not args.split:
        ap.error("--split is required unless --subset all")

    cfg = Config.load(os.path.join(args.run, "config.json"))
    if args.image_dir:
        files = sorted(f for f in os.listdir(args.image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("."))
        entries, root = [{"image_path": f} for f in files], args.image_dir
    else:
        entries = load_corpus(args.corpus)
        if args.subset != "all":
            entries = select(entries, read_json(args.split)[args.subset])
        root = args.images

    vision, llm, tokenizer, processor = load_pretrained(cfg)
    model = load_run(cfg, vision, llm, os.path.join(args.run, args.checkpoint))
    rows, stats = generate_captions(cfg, model, tokenizer, processor, entries, root, batch_size=args.batch_size)
    if os.path.exists(args.out):
        os.remove(args.out)
    append_jsonl(rows, args.out)
    write_json({**stats, "run": args.run, "checkpoint": args.checkpoint}, args.out.rsplit(".", 1)[0] + "_speed.json")
    print(stats)


if __name__ == "__main__":
    main()
