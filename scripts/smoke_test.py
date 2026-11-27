"""End-to-end check with tiny random models (no downloads, CPU, about a minute).

For every preset: number of visual tokens, the text-only loss against the full Hugging Face loss,
training, exact resume after an interruption, save/reload of connector and LoRA, generation and scoring.
Run it before the real experiments:  python scripts/smoke_test.py
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kazvlm import metrics as M  # noqa: E402
from kazvlm.config import PRESETS, make_config  # noqa: E402
from kazvlm.data import make_split, select  # noqa: E402
from kazvlm.dataset import TrainCollator, TrainDataset  # noqa: E402
from kazvlm.inference import generate_captions  # noqa: E402
from kazvlm.model import _insert_after_first, assemble, load_run, trainable_counts  # noqa: E402
from kazvlm.trainer import train  # noqa: E402
from kazvlm.utils import write_json  # noqa: E402

CAPTIONS = [
    "Бір бала футбол доппен ойнайды.", "Үстелде қызыл алмалар тұр.", "Биік ағаштар жасыл даланы қоршап тұр.",
    "Шөпте жүгіріп келе жатқан ит.", "Таулардың арасындағы үлкен мұз айдыны.", "Әйел ас үйде тамақ дайындап жатыр.",
]
EXPECTED_TOKENS = {"linear": 729, "mlp": 729, "abstractor": 169}


class TinyProcessor:
    def __call__(self, images, return_tensors="pt"):
        x = np.asarray(images.resize((384, 384)), dtype=np.float32) / 127.5 - 1.0
        return {"pixel_values": torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)}


def tiny_components():
    from tokenizers import ByteLevelBPETokenizer
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, SiglipVisionConfig, SiglipVisionModel

    torch.manual_seed(123)
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(CAPTIONS * 20 + ["Суреттегі көрініс:"], vocab_size=400, special_tokens=["<s>", "</s>", "<pad>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, bos_token="<s>", eos_token="</s>", pad_token="<pad>")
    llm = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, bos_token_id=tok.bos_token_id,
                                       eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    vision = SiglipVisionModel(SiglipVisionConfig(image_size=384, patch_size=14, hidden_size=32, intermediate_size=64,
                                                  num_hidden_layers=1, num_attention_heads=2))
    return vision, llm, tok


def trainable_state(model):
    return {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}


@torch.no_grad()
def check_loss(model, batch):
    """KazVLM.forward (LM head on text positions only) must equal the full Hugging Face loss."""
    model.eval()
    n, embeds = model._embed(batch["pixel_values"], batch["input_ids"])
    full = model.llm(inputs_embeds=embeds, attention_mask=_insert_after_first(batch["attention_mask"], n, 1),
                     labels=_insert_after_first(batch["labels"], n, -100)).loss
    ours = model(**batch)
    model.train()
    assert torch.allclose(ours, full, atol=1e-5), (ours.item(), full.item())
    return n


def main():
    torch.manual_seed(0)
    work = tempfile.mkdtemp(prefix="kazvlm_smoke_")
    rng = np.random.default_rng(0)
    entries = []
    for i in range(24):
        name = f"img{i:02d}.jpg"
        Image.fromarray(rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)).save(os.path.join(work, name))
        caps = [CAPTIONS[(i + k) % len(CAPTIONS)] for k in range(5)]
        entries.append({"image_path": name, "split": "train", "captions_en": ["x"] * 5, "captions_kk": caps})
    split = make_split(entries, seed=42, fractions=(0.5, 0.25, 0.25))
    write_json(split, os.path.join(work, "split.json"))
    train_e, val_e, test_e = (select(entries, split[k]) for k in ("train", "val", "test"))

    for preset in PRESETS:
        cfg = make_config(preset, load_in_4bit=False, micro_batch=2, grad_accum=2, eval_every=2, save_every=2,
                          log_every=1, num_workers=0, max_new_tokens=8, val_batches_during_training=2)
        vision, llm, tok = tiny_components()
        model = assemble(cfg, vision, llm, training=True)
        counts = trainable_counts(model)
        assert counts["connector"] > 0 and (counts["lora"] > 0) == cfg.lora, counts

        ds = TrainDataset(train_e, work, TinyProcessor(), seed=0)
        n_tokens = check_loss(model, TrainCollator(tok, cfg.prompt, cfg.max_caption_tokens)([ds[0], ds[1], ds[2]]))
        assert n_tokens == EXPECTED_TOKENS[cfg.connector], n_tokens

        run = os.path.join(work, preset)
        assert train(cfg, model, tok, TinyProcessor(), train_e, val_e, work, run, device="cpu", max_updates=2)["updates"] == 2
        _, llm_r, _ = tiny_components()
        resumed = assemble(cfg, vision, llm_r, training=True)
        info = train(cfg, resumed, tok, TinyProcessor(), train_e, val_e, work, run, device="cpu")
        assert info["updates"] == info["planned_updates"] == 3 and np.isfinite(info["final_val_loss_full"])
        with open(os.path.join(run, "train_log.csv")) as f:
            assert [int(line.split(",")[0]) for line in f.readlines()[1:]] == [1, 2, 3]

        ref_vision, ref_llm, _ = tiny_components()
        reference = assemble(cfg, ref_vision, ref_llm, training=True)
        train(cfg, reference, tok, TinyProcessor(), train_e, val_e, work, run + "_uninterrupted", device="cpu")
        expected = trainable_state(reference)
        assert all(torch.allclose(v, expected[k], atol=1e-6) for k, v in trainable_state(resumed).items()), "resume is not exact"

        _, llm2, tok2 = tiny_components()
        reloaded = load_run(cfg, vision, llm2, os.path.join(run, "final"))
        trained = trainable_state(resumed)
        loaded = {k: v for k, v in reloaded.named_parameters() if "connector" in k or "lora_" in k}
        assert len(trained) == len(loaded) and all(torch.equal(trained[k], loaded[k]) for k in trained)

        rows, _ = generate_captions(cfg, reloaded, tok2, TinyProcessor(), test_e, work, device="cpu", batch_size=3, num_workers=0)
        hyps, refs = [r["prediction"] for r in rows], [r["references"] for r in rows]
        bleu = M.bleu_from_stats([M.bleu_stats(h, r) for h, r in zip(hyps, refs)])
        print(f"{preset:6s} ok  image tokens={n_tokens}  trainable={counts}  val={info['final_val_loss_full']:.3f}  "
              f"BLEU={bleu:.3f}  CIDEr={M.cider_d(hyps, refs).mean():.3f}")
    print("smoke test passed:", work)


if __name__ == "__main__":
    main()
