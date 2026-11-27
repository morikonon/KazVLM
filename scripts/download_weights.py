"""Downloads the KazVLM checkpoints from the GitHub release into weights/<run>/ and verifies them.

  python scripts/download_weights.py                 # all nine runs
  python scripts/download_weights.py --runs C_seed0  # only some
"""
import argparse
import hashlib
import json
import os
import urllib.request

RELEASE = "https://github.com/morikonon/KazVLM/releases/download/weights-v1/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", help="e.g. C_seed0 B_seed1; default: all")
    ap.add_argument("--out", default=os.path.join(ROOT, "weights"))
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(ROOT, "scripts", "weights_manifest.json")))
    for name, meta in manifest.items():
        if args.runs and meta["path"].split("/")[0] not in args.runs:
            continue
        dst = os.path.join(args.out, meta["path"])
        if os.path.exists(dst) and sha256(dst) == meta["sha256"]:
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f"{meta['path']}  ({meta['bytes'] / 1e6:.0f} MB)")
        urllib.request.urlretrieve(RELEASE + name, dst + ".part")
        if sha256(dst + ".part") != meta["sha256"]:
            raise SystemExit(f"checksum mismatch: {name}")
        os.replace(dst + ".part", dst)
    print("weights ready in", args.out)


if __name__ == "__main__":
    main()
