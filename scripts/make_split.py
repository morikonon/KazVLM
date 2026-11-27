"""Creates one image-level train/val/test split that every run reuses."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm.data import load_corpus, make_split  # noqa: E402
from kazvlm.utils import write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    entries = load_corpus(args.corpus)
    split = make_split(entries, seed=args.seed)
    parts = [set(split[k]) for k in ("train", "val", "test")]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    write_json(split, args.out)
    print({k: len(split[k]) for k in ("train", "val", "test")})


if __name__ == "__main__":
    main()
