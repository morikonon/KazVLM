import csv
import json
import os
import random

import numpy as np


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_named(items):
    """['A=path', 'B=path'] -> {'A': 'path', 'B': 'path'}."""
    return dict(item.split("=", 1) for item in items)


def write_rating_sheet(path, columns, rows):
    """UTF-8 with BOM so that Excel shows Cyrillic correctly."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def read_rating_sheet(path):
    """Accepts ',', ';' (Excel with a Russian locale) or tab as the delimiter."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        dialect = csv.Sniffer().sniff(f.readline(), delimiters=",;\t")
        f.seek(0)
        return {r["item_id"]: r for r in csv.DictReader(f, dialect=dialect)}


def to_number(value):
    value = (value or "").strip().replace(",", ".")
    return float(value) if value else None
