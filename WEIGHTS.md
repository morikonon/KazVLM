# Model weights

| Source | Location | Access |
|---|---|---|
| Hugging Face | [`mukhamed2006/KazVLM`](https://huggingface.co/mukhamed2006/KazVLM) | private, requires login |
| GitHub release | [`weights-v1`](https://github.com/morikonon/KazVLM/releases/tag/weights-v1) | public |

Both hold the same nine checkpoints (three configurations × three seeds, 1.8 GB). Use `C_seed0` for
inference; the full set is only needed to reproduce the reported mean ± std.

| Model | Trained parameters | Size per seed | CIDEr-D |
|---|---|---|---|
| A | linear connector | 19 MB | 0.412 |
| B | patch-merge MLP connector | 143 MB | 0.547 |
| **C** | same connector as B + LoRA adapter | 445 MB | **0.574** |

The base models are not included. `google/siglip-so400m-patch14-384` and `issai/LLama-3.1-KazLLM-1.0-8B`
are downloaded from the Hugging Face Hub on first run.

## Download

Run from the repository root.

**Hugging Face**

```bash
pip install -U huggingface_hub
hf auth login
hf download mukhamed2006/KazVLM --include "C_seed0/*" --local-dir weights    # one checkpoint
hf download mukhamed2006/KazVLM --include "*_seed*/*" --local-dir weights    # all nine
```

**GitHub release**

```bash
python scripts/download_weights.py --runs C_seed0    # one checkpoint
python scripts/download_weights.py                   # all nine
```

## Verify

`download_weights.py` checks SHA-256 against `scripts/weights_manifest.json`. It skips valid files and
re-downloads missing or corrupted ones from the GitHub release, so it also verifies files obtained from
Hugging Face.

## Layout

```
weights/C_seed0/
├── config.json
└── best/
    ├── connector.pt
    └── lora/                        # C only
        ├── adapter_config.json
        └── adapter_model.safetensors
```

## Inference

Requirements: NVIDIA GPU with ≥ 16 GB memory (4-bit loading uses CUDA) and access to the gated
[KazLLM](https://huggingface.co/issai/LLama-3.1-KazLLM-1.0-8B) repository.

```bash
pip install -r requirements.txt
python scripts/generate.py --run weights/C_seed0 --image-dir my_photos --out captions.jsonl
```

`--image-dir` takes a folder of `.jpg`, `.jpeg` or `.png` files.

## Troubleshooting

| Error | Fix |
|---|---|
| `401` / `404` on `mukhamed2006/KazVLM` | run `hf auth login` with an account that has access |
| `403` / gated repo on KazLLM | accept the licence on the model page |
| `403` with a fine-grained token | grant the token read access to the repository |
| `CUDA out of memory` | lower `--batch-size` (default 16) |
| `checksum mismatch` | rerun the download script |

## License

CC BY-NC 4.0, inherited from KazLLM.
