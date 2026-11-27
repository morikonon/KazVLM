import os

import torch
from PIL import Image
from torch.utils.data import Dataset

from .data import caption_for_step


def encode_prompt(tokenizer, prompt):
    """[BOS] + prompt; KazVLM inserts the image tokens right after BOS."""
    return [tokenizer.bos_token_id] + tokenizer(prompt, add_special_tokens=False)["input_ids"]


def load_pixels(image_processor, path):
    with Image.open(path) as image:
        return image_processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"][0]


class TrainDataset(Dataset):
    def __init__(self, entries, images_root, image_processor, seed):
        self.entries, self.root, self.proc, self.seed = entries, images_root, image_processor, seed
        self.epoch = 0

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        return {
            "pixel_values": load_pixels(self.proc, os.path.join(self.root, e["image_path"])),
            "caption": caption_for_step(e, i, self.epoch, self.seed),
        }


class ImageDataset(Dataset):
    def __init__(self, entries, images_root, image_processor):
        self.entries, self.root, self.proc = entries, images_root, image_processor

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        return {
            "pixel_values": load_pixels(self.proc, os.path.join(self.root, e["image_path"])),
            "image_path": e["image_path"],
            "references": e.get("captions_kk", []),
        }


def collate_images(batch):
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "image_path": [b["image_path"] for b in batch],
        "references": [b["references"] for b in batch],
    }


class TrainCollator:
    """[BOS][prompt][ caption][EOS], right-padded; loss only on caption and EOS."""

    def __init__(self, tokenizer, prompt, max_caption_tokens):
        self.tok = tokenizer
        self.prompt_ids = encode_prompt(tokenizer, prompt)
        self.max_caption_tokens = max_caption_tokens

    def __call__(self, batch):
        captions = self.tok([" " + b["caption"].strip() for b in batch], add_special_tokens=False)["input_ids"]
        captions = [c[: self.max_caption_tokens - 1] + [self.tok.eos_token_id] for c in captions]
        p = len(self.prompt_ids)
        length = p + max(map(len, captions))
        input_ids = torch.full((len(batch), length), self.tok.pad_token_id, dtype=torch.long)
        attention = torch.zeros((len(batch), length), dtype=torch.long)
        labels = torch.full((len(batch), length), -100, dtype=torch.long)
        input_ids[:, :p] = torch.tensor(self.prompt_ids)
        for j, c in enumerate(captions):
            end = p + len(c)
            input_ids[j, p:end] = labels[j, p:end] = torch.tensor(c)
            attention[j, :end] = 1
        return {
            "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
            "input_ids": input_ids,
            "attention_mask": attention,
            "labels": labels,
        }
