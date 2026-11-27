import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearConnector(nn.Module):
    def __init__(self, d_vision, d_llm):
        super().__init__()
        self.proj = nn.Linear(d_vision, d_llm)

    def forward(self, v):
        return self.proj(v)


class MLPConnector(nn.Module):
    def __init__(self, d_in, d_llm):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm))

    def forward(self, x):
        return self.net(x)


class TokenMergeAbstractor(nn.Module):
    """Concatenates each 2x2 block of patch vectors (space-to-depth) and projects it with an MLP.

    An odd grid (27x27 for SigLIP-SO400M/384) is cropped to the largest even size (26x26),
    giving 13x13 = 169 visual tokens.
    """

    def __init__(self, d_vision, d_llm):
        super().__init__()
        self.mlp = MLPConnector(4 * d_vision, d_llm)

    def forward(self, v):
        b, n, d = v.shape
        side = round(n ** 0.5)
        if side * side != n:
            raise ValueError(f"expected a square patch grid, got {n} tokens")
        half = side // 2
        grid = v.reshape(b, side, side, d)[:, :2 * half, :2 * half]
        grid = grid.reshape(b, half, 2, half, 2, d).permute(0, 1, 3, 2, 4, 5)
        return self.mlp(grid.reshape(b, half * half, 4 * d))


CONNECTORS = {"linear": LinearConnector, "mlp": MLPConnector, "abstractor": TokenMergeAbstractor}


def _insert_after_first(x, n, value):
    return torch.cat([x[:, :1], x.new_full((x.shape[0], n), value), x[:, 1:]], dim=1)


class KazVLM(nn.Module):
    """Input sequence: [BOS][image tokens][prompt][caption][EOS]."""

    def __init__(self, vision, llm, connector):
        super().__init__()
        self.vision, self.llm, self.connector = vision, llm, connector
        self.vision.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        return self

    def encode_images(self, pixel_values):
        with torch.no_grad():
            feats = self.vision(pixel_values=pixel_values.to(self.vision.dtype)).last_hidden_state
        return self.connector(feats.to(next(self.connector.parameters()).dtype))

    def _embed(self, pixel_values, input_ids):
        image = self.encode_images(pixel_values)
        text = self.llm.get_input_embeddings()(input_ids)
        return image.shape[1], torch.cat([text[:, :1], image.to(text.dtype), text[:, 1:]], dim=1)

    def forward(self, pixel_values, input_ids, attention_mask, labels):
        """Mean caption-token cross-entropy. The LM head runs only on positions that predict text
        (image tokens carry no labels), which saves ~3 GB for the 729-token linear connector."""
        n, embeds = self._embed(pixel_values, input_ids)
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        hidden = base.get_decoder()(inputs_embeds=embeds, attention_mask=_insert_after_first(attention_mask, n, 1),
                                    use_cache=False).last_hidden_state
        logits = base.get_output_embeddings()(hidden[:, -input_ids.shape[1]:-1]).float()
        return F.cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)

    @torch.no_grad()
    def generate(self, pixel_values, prompt_ids, **generate_kwargs):
        ids = prompt_ids.to(pixel_values.device).expand(pixel_values.shape[0], -1)
        _, embeds = self._embed(pixel_values, ids)
        mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
        return self.llm.generate(inputs_embeds=embeds, attention_mask=mask, **generate_kwargs)


def load_pretrained(cfg, device="cuda"):
    from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, SiglipVisionModel

    tokenizer = AutoTokenizer.from_pretrained(cfg.llm_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = None
    if cfg.load_in_4bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
    llm = AutoModelForCausalLM.from_pretrained(cfg.llm_name, quantization_config=quant, dtype=torch.bfloat16, device_map={"": device})
    vision = SiglipVisionModel.from_pretrained(cfg.vision_name, dtype=torch.bfloat16).to(device)
    processor = AutoImageProcessor.from_pretrained(cfg.vision_name)
    return vision, llm, tokenizer, processor


def assemble(cfg, vision, llm, training, adapter_dir=None):
    """Training: frozen LLM (+ fresh LoRA if cfg.lora). Inference: LoRA adapter of the same run."""
    from peft import LoraConfig, PeftModel, get_peft_model

    llm.requires_grad_(False)
    if training:
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        llm.enable_input_require_grads()
        if cfg.lora:
            llm = get_peft_model(llm, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                                 target_modules=list(cfg.lora_targets), task_type="CAUSAL_LM"))
    elif cfg.lora:
        llm = PeftModel.from_pretrained(llm, adapter_dir)
    connector = CONNECTORS[cfg.connector](vision.config.hidden_size, llm.config.hidden_size).to(vision.device)
    return KazVLM(vision, llm, connector)


def trainable_counts(model):
    return {
        "connector": sum(p.numel() for p in model.connector.parameters() if p.requires_grad),
        "lora": sum(p.numel() for p in model.llm.parameters() if p.requires_grad),
    }


def save_trainable(model, cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.connector.state_dict(), os.path.join(out_dir, "connector.pt"))
    if cfg.lora:
        model.llm.save_pretrained(os.path.join(out_dir, "lora"))


def load_run(cfg, vision, llm, ckpt_dir):
    """Connector and LoRA adapter both come from the same checkpoint directory."""
    model = assemble(cfg, vision, llm, training=False, adapter_dir=os.path.join(ckpt_dir, "lora"))
    model.connector.load_state_dict(torch.load(os.path.join(ckpt_dir, "connector.pt"), map_location="cpu", weights_only=True))
    return model.eval()
