import json
from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    preset: str = "C"
    connector: str = "abstractor"
    lora: bool = True
    llm_name: str = "issai/LLama-3.1-KazLLM-1.0-8B"
    vision_name: str = "google/siglip-so400m-patch14-384"
    load_in_4bit: bool = True
    lora_r: int = 32
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_targets: list = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"])
    prompt: str = "Суреттегі көрініс:"
    max_caption_tokens: int = 96
    lr: float = 1e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    micro_batch: int = 8
    grad_accum: int = 8
    epochs: int = 1
    seed: int = 0
    log_every: int = 10
    eval_every: int = 200
    val_batches_during_training: int = 125
    save_every: int = 200
    num_workers: int = 2
    max_new_tokens: int = 40
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 3

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))


# Same learning rate, batch size, prompt and abstractor for every preset, so that
# A vs B isolates the connector and B vs C isolates LoRA. A_mlp is the optional
# ablation that separates token compression from connector capacity.
PRESETS = {
    "A": dict(connector="linear", lora=False),
    "B": dict(connector="abstractor", lora=False),
    "C": dict(connector="abstractor", lora=True),
    "A_mlp": dict(connector="mlp", lora=False),
}


def make_config(preset, **overrides):
    cfg = Config(preset=preset, **PRESETS[preset])
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    return cfg
