import contextlib
import csv
import itertools
import math
import os
import time

import torch
from torch.utils.data import DataLoader, Subset

from .dataset import TrainCollator, TrainDataset
from .model import save_trainable, trainable_counts
from .utils import write_json


def autocast(device):
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def validation_loss(model, loader, device, max_batches=None):
    model.eval()
    losses = []
    for batch in itertools.islice(loader, max_batches):
        with autocast(device):
            losses.append(model(**to_device(batch, device)).item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def _append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def _trim_log(path, last_update):
    """Keeps rows up to the saved state; later rows are logged again after resuming."""
    if not os.path.exists(path):
        return
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["update"]) <= last_update]
    os.remove(path)
    for row in rows:
        _append_csv(path, row)


def train(cfg, model, tokenizer, processor, train_entries, val_entries, images_root, out_dir,
          device="cuda", resume=True, max_updates=None, wandb_run=None):
    os.makedirs(out_dir, exist_ok=True)
    cfg.save(os.path.join(out_dir, "config.json"))
    collate = TrainCollator(tokenizer, cfg.prompt, cfg.max_caption_tokens)
    train_ds = TrainDataset(train_entries, images_root, processor, cfg.seed)
    val_ds = TrainDataset(val_entries, images_root, processor, seed=12345)
    # Loaders get their own generator so that they do not consume the global RNG (exact resume).
    val_loader = DataLoader(val_ds, batch_size=cfg.micro_batch, shuffle=False, collate_fn=collate,
                            num_workers=cfg.num_workers, generator=torch.Generator())

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    updates_per_epoch = len(train_ds) // (cfg.micro_batch * cfg.grad_accum)
    if updates_per_epoch == 0:
        raise ValueError("fewer training images than one optimizer update (micro_batch * grad_accum)")
    planned = updates_per_epoch * cfg.epochs
    stop = planned if max_updates is None else min(max_updates, planned)
    warmup = max(1, int(cfg.warmup_ratio * planned))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, planned - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    update, best_val, elapsed_before = 0, float("inf"), 0.0
    last_path = os.path.join(out_dir, "last_state.pt")
    if resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.connector.load_state_dict(state["connector"])
        if cfg.lora:
            from peft import set_peft_model_state_dict
            set_peft_model_state_dict(model.llm, state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        update, best_val, elapsed_before = state["update"], state["best_val"], state["elapsed"]
        torch.set_rng_state(state["rng"])
        if state["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"resumed from update {update}")
    train_log, val_log = os.path.join(out_dir, "train_log.csv"), os.path.join(out_dir, "val_log.csv")
    for path in (train_log, val_log):
        _trim_log(path, update)

    def save_state():
        lora = None
        if cfg.lora:
            from peft import get_peft_model_state_dict
            lora = get_peft_model_state_dict(model.llm)
        torch.save({
            "connector": model.connector.state_dict(),
            "lora": lora,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "update": update,
            "best_val": best_val,
            "elapsed": elapsed_before + time.time() - start,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    start, window, window_n = time.time(), 0.0, 0
    micro_per_epoch = updates_per_epoch * cfg.grad_accum
    while update < stop:
        epoch = update // updates_per_epoch
        done_in_epoch = (update % updates_per_epoch) * cfg.grad_accum * cfg.micro_batch
        train_ds.epoch = epoch
        order = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(cfg.seed + epoch)).tolist()
        order = order[done_in_epoch: micro_per_epoch * cfg.micro_batch]
        loader = DataLoader(Subset(train_ds, order), batch_size=cfg.micro_batch, shuffle=False,
                            collate_fn=collate, num_workers=cfg.num_workers, pin_memory=device == "cuda", drop_last=True,
                            generator=torch.Generator())
        optimizer.zero_grad(set_to_none=True)
        for micro, batch in enumerate(loader):
            with autocast(device):
                loss = model(**to_device(batch, device))
            (loss / cfg.grad_accum).backward()
            window += loss.detach()
            window_n += 1
            if (micro + 1) % cfg.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update += 1
            if update % cfg.log_every == 0:
                row = {"update": update, "train_loss": float(window) / window_n, "lr": scheduler.get_last_lr()[0],
                       "elapsed_s": elapsed_before + time.time() - start}
                _append_csv(train_log, row)
                if wandb_run:
                    wandb_run.log(row, step=update)
                window, window_n = 0.0, 0
            if update % cfg.eval_every == 0 or update == stop:
                val = validation_loss(model, val_loader, device, cfg.val_batches_during_training)
                _append_csv(val_log, {"update": update, "val_loss": val})
                if wandb_run:
                    wandb_run.log({"val_loss": val}, step=update)
                if val < best_val:
                    best_val = val
                    save_trainable(model, cfg, os.path.join(out_dir, "best"))
                print(f"update {update}/{planned}  val_loss {val:.4f}  best {best_val:.4f}")
            if update % cfg.save_every == 0 or update == stop:
                save_state()
            if update >= stop:
                break

    save_trainable(model, cfg, os.path.join(out_dir, "final"))
    full_val = validation_loss(model, val_loader, device)
    info = {
        "preset": cfg.preset,
        "seed": cfg.seed,
        "updates": update,
        "planned_updates": planned,
        "best_val_loss_subset": best_val,
        "final_val_loss_full": full_val,
        "wall_time_h": (elapsed_before + time.time() - start) / 3600,
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "trainable_params": trainable_counts(model),
        "train_images": len(train_entries),
        "val_images": len(val_entries),
    }
    write_json(info, os.path.join(out_dir, "run_info.json"))
    return info
