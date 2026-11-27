"""Trains one configuration (A, B, C or A_mlp) with one seed; resumes after a Colab disconnect."""
import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm.config import PRESETS, make_config  # noqa: E402
from kazvlm.data import drop_missing_images, load_corpus, select  # noqa: E402
from kazvlm.model import assemble, load_pretrained, trainable_counts  # noqa: E402
from kazvlm.trainer import train  # noqa: E402
from kazvlm.utils import read_json, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(PRESETS))
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True, help="root folder for runs; the run goes to <out>/<preset>_seed<seed>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--micro-batch", type=int)
    ap.add_argument("--grad-accum", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-updates", type=int, help="stop early, e.g. for a timing test")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--wandb-project")
    args = ap.parse_args()

    cfg = make_config(args.preset, seed=args.seed, lr=args.lr, micro_batch=args.micro_batch,
                      grad_accum=args.grad_accum, epochs=args.epochs)
    set_seed(cfg.seed)
    run_dir = os.path.join(args.out, f"{cfg.preset}_seed{cfg.seed}")
    info_path = os.path.join(run_dir, "run_info.json")
    if not args.no_resume and args.max_updates is None and os.path.exists(info_path):
        info = read_json(info_path)
        if info["updates"] >= info["planned_updates"]:
            print(f"{run_dir} is already finished; use --no-resume to train it again")
            return

    entries, missing = drop_missing_images(load_corpus(args.corpus), args.images)
    if missing:
        print(f"warning: {missing} images not found under {args.images} and skipped")
    split = read_json(args.split)
    present = {e["image_path"] for e in entries}
    train_entries = select(entries, [i for i in split["train"] if i in present])
    val_entries = select(entries, [i for i in split["val"] if i in present])

    vision, llm, tokenizer, processor = load_pretrained(cfg)
    model = assemble(cfg, vision, llm, training=True)
    print(cfg.preset, "trainable parameters:", trainable_counts(model))

    wandb_run = None
    if args.wandb_project:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, name=os.path.basename(run_dir), config=asdict(cfg))

    info = train(cfg, model, tokenizer, processor, train_entries, val_entries, args.images, run_dir,
                 resume=not args.no_resume, max_updates=args.max_updates, wandb_run=wandb_run)
    print(info)
    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
