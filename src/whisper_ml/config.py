"""Training configuration. Defaults fit a free Colab T4 (16 GB) in about 2 hours."""

from __future__ import annotations

from dataclasses import dataclass, field

from .data import DataConfig


@dataclass
class TrainConfig:
    base_model: str = "openai/whisper-large-v3-turbo"
    language: str = "malayalam"
    task: str = "transcribe"
    output_dir: str = "outputs/whisper-large-v3-turbo-ml-lora"
    hub_model_id: str | None = None  # e.g. "Suhail1011/whisper-large-v3-turbo-malayalam"

    # LoRA
    use_lora: bool = True
    # Adapt only the decoder and keep the audio encoder frozen. No gradients flow
    # through the 32-layer encoder, which makes a T4 step ~3x faster.
    freeze_encoder: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_targets: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])

    # Optimisation
    learning_rate: float = 1e-4
    warmup_steps: int = 100
    max_steps: int = 2000
    per_device_batch_size: int = 16
    # Validation generates text while training state is still in memory; a smaller batch keeps it on small GPUs.
    per_device_eval_batch_size: int | None = None  # None -> per_device_batch_size
    gradient_accumulation_steps: int = 1
    fp16: bool = True
    gradient_checkpointing: bool = False  # only worth it when training the encoder
    dataloader_num_workers: int = 2  # overlap audio decoding with GPU work
    eval_steps: int = 500
    save_steps: int = 500
    generation_max_length: int = 225
    seed: int = 42
    report_to: list[str] = field(default_factory=lambda: ["tensorboard"])  # e.g. ["mlflow", "tensorboard"]

    # Validation is generation-based and slow; 500 utterances keeps each eval to a few minutes.
    data: DataConfig = field(default_factory=lambda: DataConfig(max_eval_samples=500))


SMOKE = TrainConfig(
    base_model="openai/whisper-tiny",
    output_dir="outputs/smoke",
    max_steps=10,
    per_device_batch_size=2,
    eval_steps=10,
    save_steps=10,
    fp16=False,
    gradient_checkpointing=False,
    data=DataConfig(max_train_samples=16, max_eval_samples=8),
)
