import os
import random

from .utils import read_json


def load_corpus(path):
    """Entries: {'image_path', 'split', 'captions_en', 'captions_kk'}; images without Kazakh captions are dropped."""
    return [e for e in read_json(path) if e.get("captions_kk")]


def drop_missing_images(entries, images_root):
    kept = [e for e in entries if os.path.exists(os.path.join(images_root, e["image_path"]))]
    return kept, len(entries) - len(kept)


def make_split(entries, seed=42, fractions=(0.9, 0.05, 0.05)):
    """Image-level random split, fixed by seed and shared by every run."""
    ids = sorted(e["image_path"] for e in entries)
    random.Random(seed).shuffle(ids)
    n_train = int(fractions[0] * len(ids))
    n_val = int(fractions[1] * len(ids))
    return {
        "seed": seed,
        "train": ids[:n_train],
        "val": ids[n_train:n_train + n_val],
        "test": ids[n_train + n_val:],
    }


def select(entries, ids):
    by_path = {e["image_path"]: e for e in entries}
    missing = [i for i in ids if i not in by_path]
    if missing:
        raise KeyError(f"{len(missing)} split ids are not in the corpus, e.g. {missing[:3]}")
    return [by_path[i] for i in ids]


def caption_for_step(entry, index, epoch, seed):
    """Deterministic choice of one of the image's captions for a given epoch."""
    captions = entry["captions_kk"]
    return captions[random.Random(f"{seed}-{epoch}-{index}").randrange(len(captions))]
