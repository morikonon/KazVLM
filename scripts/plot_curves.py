"""Training and validation loss of several runs on one figure (x-axis: optimizer updates).

  python scripts/plot_curves.py --run "Model A=runs/A_seed0" --run "Model C=runs/C_seed0" --out figure2.png
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm.utils import parse_named  # noqa: E402


def read(path, column):
    if not os.path.exists(path):
        print("missing", path)
        return [], []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [int(r["update"]) for r in rows], [float(r[column]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="LABEL=run_folder (repeat)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"]})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for label, folder in parse_named(args.run).items():
        axes[0].plot(*read(os.path.join(folder, "train_log.csv"), "train_loss"), label=label, lw=1.4)
        axes[1].plot(*read(os.path.join(folder, "val_log.csv"), "val_loss"), label=label, lw=1.4, marker="o", ms=3)
    for ax, title in zip(axes, ("a) training loss", "b) validation loss")):
        ax.set_xlabel("optimizer updates")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=300)
    print("saved", args.out)


if __name__ == "__main__":
    main()
