import time

import torch
from torch.utils.data import DataLoader

from .dataset import ImageDataset, collate_images, encode_prompt
from .trainer import autocast


def eos_ids(tokenizer, llm):
    ids = {tokenizer.eos_token_id}
    configured = getattr(llm.generation_config, "eos_token_id", None)
    ids.update([configured] if isinstance(configured, int) else configured or [])
    return sorted(i for i in ids if i is not None)


def clean_caption(text):
    return text.strip().split("\n")[0].strip()


def generate_captions(cfg, model, tokenizer, processor, entries, images_root, device="cuda", batch_size=16, num_workers=2):
    """Greedy decoding with the training prompt; returns rows and throughput statistics."""
    prompt_ids = torch.tensor([encode_prompt(tokenizer, cfg.prompt)])
    loader = DataLoader(ImageDataset(entries, images_root, processor), batch_size=batch_size, shuffle=False,
                        collate_fn=collate_images, num_workers=num_workers, pin_memory=device == "cuda")
    kwargs = dict(
        max_new_tokens=cfg.max_new_tokens,
        do_sample=False,
        num_beams=1,
        repetition_penalty=cfg.repetition_penalty,
        no_repeat_ngram_size=cfg.no_repeat_ngram_size,
        eos_token_id=eos_ids(tokenizer, model.llm),
        pad_token_id=tokenizer.pad_token_id,
    )
    rows, new_tokens = [], 0
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for batch in loader:
        with autocast(device):
            out = model.generate(batch["pixel_values"].to(device, non_blocking=True), prompt_ids, **kwargs)
        new_tokens += int((out != tokenizer.pad_token_id).sum())
        for path, refs, raw in zip(batch["image_path"], batch["references"], tokenizer.batch_decode(out, skip_special_tokens=True)):
            rows.append({"image_path": path, "prediction": clean_caption(raw), "raw": raw, "references": refs})
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.time() - start
    stats = {
        "images": len(rows),
        "seconds": seconds,
        "images_per_s": len(rows) / seconds,
        "generated_tokens_per_s": new_tokens / seconds,
        "batch_size": batch_size,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }
    return rows, stats
