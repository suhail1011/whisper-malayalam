"""LoRA fine-tuning of Whisper on Malayalam.

python -m whisper_ml.train                 # full run (Colab T4 / any >=16 GB GPU)
python -m whisper_ml.train --smoke         # 10 steps on whisper-tiny, CPU-friendly
python -m whisper_ml.train --max-steps 4000 --hub-model-id you/whisper-ml
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import SMOKE, TrainConfig
from .metrics import rates
from .normalize import normalize_malayalam


@dataclass
class SpeechCollator:  # pragma: no cover - exercised in the notebook
    """Extracts log-mel features on the fly, so nothing large is cached to disk.

    Pre-computing features for IMaSC would need ~33 GB (80x3000 float32 per
    clip), more than a Colab runtime has free.
    """

    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict]) -> dict:
        audio = [f["audio"] for f in features]
        batch = self.processor.feature_extractor(
            [a["array"] for a in audio], sampling_rate=audio[0]["sampling_rate"], return_tensors="pt"
        )
        lab = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        ids = lab["input_ids"].masked_fill(lab.attention_mask.ne(1), -100)
        if (ids[:, 0] == self.decoder_start_token_id).all().cpu().item():
            ids = ids[:, 1:]
        return {"input_features": batch["input_features"], "labels": ids}


def lora_target_modules(cfg: TrainConfig) -> list[str] | str:
    """Module names for LoRA. With a frozen encoder, a regex restricted to the decoder."""
    if not cfg.freeze_encoder:
        return cfg.lora_targets
    return rf"^model\.decoder\..*\.({'|'.join(cfg.lora_targets)})$"


def _checkpointing_kwarg(args_cls, enabled: bool) -> dict:
    """transformers 5.x renamed gradient_checkpointing -> activation_checkpointing."""
    import dataclasses

    names = {f.name for f in dataclasses.fields(args_cls)}
    return {"activation_checkpointing" if "activation_checkpointing" in names else "gradient_checkpointing": enabled}


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs GPU stack
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--base-model")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--output-dir")
    p.add_argument("--hub-model-id")
    p.add_argument("--no-lora", action="store_true")
    p.add_argument("--eval-steps", type=int, help="also sets save_steps")
    p.add_argument("--max-eval-samples", type=int)
    p.add_argument("--resume", action="store_true", help="resume from the last checkpoint in output_dir")
    args = p.parse_args(argv)

    cfg = SMOKE if args.smoke else TrainConfig()
    overrides = {
        "base_model": "base_model",
        "max_steps": "max_steps",
        "batch_size": "per_device_batch_size",
        "output_dir": "output_dir",
        "hub_model_id": "hub_model_id",
    }
    for name, attr in overrides.items():
        if getattr(args, name) is not None:
            setattr(cfg, attr, getattr(args, name))
    if args.no_lora:
        cfg.use_lora = False
    if args.eval_steps:
        cfg.eval_steps = cfg.save_steps = args.eval_steps
    if args.max_eval_samples:
        cfg.data.max_eval_samples = args.max_eval_samples
    train(cfg, resume=args.resume)


def train(cfg: TrainConfig, resume: bool = False) -> Path:  # pragma: no cover - needs GPU stack
    """Fine-tune per `cfg`, merge LoRA adapters, save an fp16 model to `<output_dir>/final` and return that path."""
    import torch
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor

    from .data import load_splits

    processor = WhisperProcessor.from_pretrained(cfg.base_model, language=cfg.language, task=cfg.task)
    # transformers 5 loads the checkpoint's stored dtype (fp16 for Whisper) by default. Keep fp32 master
    # weights: fp16 AMP handles speed, and generation during evaluation gets fp32 features.
    model = WhisperForConditionalGeneration.from_pretrained(cfg.base_model, dtype=torch.float32)
    model.generation_config.language = cfg.language
    model.generation_config.task = cfg.task
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False

    if cfg.use_lora:
        from peft import LoraConfig, get_peft_model

        if cfg.gradient_checkpointing and not cfg.freeze_encoder:
            model.enable_input_require_grads()
        model = get_peft_model(
            model,
            LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=lora_target_modules(cfg),
                bias="none",
            ),
        )
        model.print_trainable_parameters()
    elif cfg.freeze_encoder:
        model.model.encoder.requires_grad_(False)

    ds = load_splits(cfg.data)

    # Tokenize text only; audio is decoded lazily by the collator.
    ds = ds.map(lambda t: {"labels": processor.tokenizer(t).input_ids}, input_columns=["sentence"])
    max_label = model.config.max_target_positions
    ds = ds.filter(lambda lab: len(lab) <= max_label, input_columns=["labels"])

    def compute_metrics(pred):
        ids = pred.label_ids
        ids[ids == -100] = processor.tokenizer.pad_token_id
        hyps = processor.batch_decode(pred.predictions, skip_special_tokens=True)
        refs = processor.batch_decode(ids, skip_special_tokens=True)
        return {k: v * 100 for k, v in rates(refs, hyps, normalize_malayalam).items()}

    targs = Seq2SeqTrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size or cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        max_steps=cfg.max_steps,
        fp16=cfg.fp16 and torch.cuda.is_available(),
        **_checkpointing_kwarg(Seq2SeqTrainingArguments, cfg.gradient_checkpointing),
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        save_total_limit=2,
        logging_steps=25,
        predict_with_generate=True,
        generation_max_length=cfg.generation_max_length,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=cfg.dataloader_num_workers,
        label_names=["labels"],
        report_to=cfg.report_to,
        seed=cfg.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=SpeechCollator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics,
        processing_class=processor,
    )
    trainer.train(resume_from_checkpoint=resume or None)

    out = Path(cfg.output_dir) / "final"
    if cfg.use_lora:
        model = model.merge_and_unload()
    model.to(torch.float16).save_pretrained(out)  # half-size upload; Whisper is distributed in fp16
    processor.save_pretrained(out)
    (out / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
    print(f"[train] merged model saved to {out}")
    return out


if __name__ == "__main__":  # pragma: no cover
    main()
