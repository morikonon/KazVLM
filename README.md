# KazVLM: Kazakh image captioning with a frozen vision encoder and KazLLM

KazVLM connects a frozen SigLIP vision encoder to the Kazakh LLM KazLLM-1.0-8B (4-bit) and trains it on
COCO-2014 captions machine-translated into Kazakh. Three configurations isolate the effect of the connector
and of LoRA:

| | Connector | Visual tokens | LLM |
|---|---|---|---|
| **A** | Linear projection 1152 → 4096 | 729 | frozen |
| **B** | 2×2 patch merge + GELU MLP (4608 → 4096 → 4096) | 169 | frozen |
| **C** | same as B | 169 | QLoRA, r = 32, α = 16 (q, k, v, gate, up, down) |

![Architecture](figures/architecture.png)

## Results

COCO-2014-Kazakh test split: 5,664 images, 5 references each. Mean ± std over 3 seeds; 95% bootstrap
confidence intervals per run are in [`results/test_3seeds/results.md`](results/test_3seeds/results.md).
Within every seed, A–B, A–C and B–C differ significantly on all metrics (paired bootstrap, p < 0.01),
except BERTScore B vs C in seed 1 (p = 0.06): [`paired_tests.csv`](results/test_3seeds/paired_tests.csv).

| Model | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | chrF++ | BERTScore-F1 |
|---|---|---|---|---|---|---|
| A | 0.109 ± 0.001 | 0.258 ± 0.001 | 0.331 ± 0.002 | 0.412 ± 0.008 | 0.334 ± 0.001 | 0.9301 ± 0.0003 |
| B | 0.156 ± 0.003 | 0.315 ± 0.002 | 0.384 ± 0.002 | 0.547 ± 0.007 | 0.378 ± 0.001 | 0.9351 ± 0.0003 |
| C | 0.170 ± 0.002 | 0.327 ± 0.001 | 0.394 ± 0.001 | 0.574 ± 0.003 | 0.388 ± 0.001 | 0.9358 ± 0.0002 |

For scale: BERTScore (xlm-roberta-large) between random caption pairs is 0.900.

**Karpathy test split** (5,000 images, references translated with NLLB-200), seed-0 models vs. the
Kazakh VLM Qolda used zero-shot:

| Model | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | chrF++ | BERTScore-F1 | Words / caption |
|---|---|---|---|---|---|---|---|
| KazVLM-A | 0.102 | 0.249 | 0.320 | 0.407 | 0.327 | 0.929 | 6.0 |
| KazVLM-B | 0.141 | 0.293 | 0.362 | 0.521 | 0.364 | 0.933 | 5.9 |
| KazVLM-C | 0.162 | 0.311 | 0.379 | 0.565 | 0.378 | 0.935 | 5.9 |
| Qolda (zero-shot) | 0.028 | 0.205 | 0.238 | 0.200 | 0.283 | 0.911 | 10.8 |

**Efficiency** (one A100 40 GB, 1,592 updates, means over seeds):

| Model | Visual tokens | Trainable params | Train time (h) | Peak memory (GB) | Inference (img/s) | Val loss |
|---|---|---|---|---|---|---|
| A | 729 | 4.7 M | 7.3 | 9.4 | 5.7 | 0.964 |
| B | 169 | 35.7 M | 2.5 | 8.6 | 7.9 | 0.857 |
| C | 169 | 35.7 M + 75.5 M LoRA | 3.1 | 9.7 | 4.8 | 0.767 |

![Training curves](figures/training_curves.png)

**Qualitative examples** (images from the paper, not included in this repository):

| Image | KazVLM-C output | English gloss |
|---|---|---|
| boy football | Жас бала алаңда футбол доппен ойнап жатыр. | A young child is playing with a football on a field. |
| apples | Ағаш қораптағы алма. | Apples in a wooden box. |
| forest | Ағаштар мен шөптер өскен жер. | A place where trees and grass grow. |
| dog | Қоңыр ит шөпті далада жүгіріп жұртып жатыр. | A brown dog is running … in a grassy field. («жұртып» is not a Kazakh word) |
| medeu | Үлкен ғимараттың жанындағы таулар. | Mountains next to a large building. (Medeu is not recognised) |

## Repository

```
kazvlm/              model, data, training loop, metrics
scripts/             train, generate, evaluate, split, curves, NLLB translation, human-evaluation sheets
scripts/pipeline/    the exact shell pipelines used for the paper runs (paths point to our server)
baselines/qolda_hf.py  zero-shot Qolda captions (InternVL3.5 tiling, thinking off)
data/                split.json (seed 42, by image), karpathy_test_kk.json
results/             metrics, CIs, paired tests, per-image scores, diagnostics, predictions, run logs
figures/             architecture and training curves
tests/               metric unit tests
```

`results/runs/<model>_seed<k>/` holds the config, run info, and the full train / validation loss logs of
every run. `results/predictions/` holds every generated caption (`.jsonl.gz`, one JSON object per line).

## Setup

```bash
pip install -r requirements.txt
huggingface-cli login
```

KazLLM is gated: accept its licence at https://huggingface.co/issai/LLama-3.1-KazLLM-1.0-8B first.
Training and evaluation need a GPU with ≥ 16 GB memory; all reported runs used one A100 40 GB.

## Data

The training corpus (`coco_kazakh_train_FULL.json`) holds the five COCO-2014 captions of every image in the
Karpathy training split (train + restval, 113,287 images), translated into Kazakh with NLLB-200
(nllb-200-3.3B); 23 images without a Kazakh caption were dropped, leaving 113,264. Karpathy validation and
test images are not in the corpus. `scripts/translate_nllb.py` regenerates it. Images: COCO 2014
`train2014/` and `val2014/` under one root folder. `data/split.json` lists the 101,937 / 5,663 / 5,664
train / validation / test images (split by image, seed 42).

## Reproduce

```bash
python scripts/train.py --preset C --seed 0 --corpus CORPUS.json --images COCO_ROOT --split data/split.json --out runs
python scripts/generate.py --run runs/C_seed0 --corpus CORPUS.json --images COCO_ROOT --split data/split.json --out preds/C_seed0.jsonl
python scripts/evaluate.py --pred A_seed0=preds/A_seed0.jsonl --pred C_seed0=preds/C_seed0.jsonl --out results
```

Presets `A`, `B`, `C` share every hyper-parameter: lr 1e-4, effective batch 64, 3% warm-up + cosine,
max 96 caption tokens, gradient clipping 1.0, validation every 200 updates, best checkpoint by validation
loss. Training resumes automatically from the last checkpoint. `evaluate.py` adds `NAME_seedK` runs into
mean ± std; `--legacy` reproduces the first-version (single-reference) scores.

## Pretrained weights

The connector (and LoRA adapter for C) of all nine runs, 1.8 GB, are attached to the
[`weights-v1` release](https://github.com/morikonon/KazVLM/releases/tag/weights-v1).
The script downloads them into `weights/<run>/` and checks their SHA-256:

```bash
python scripts/download_weights.py --runs C_seed0
python scripts/generate.py --run weights/C_seed0 --image-dir my_photos --out captions.jsonl
```

The base models (SigLIP-so400m-patch14-384, KazLLM-1.0-8B) are downloaded from the Hugging Face Hub.

## License

Weights inherit the CC BY-NC 4.0 licence of KazLLM. COCO images are under their original Flickr licences.
