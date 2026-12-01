"""Offline checks of the training stack (skipped unless the `train` extra is installed).

Uses a randomly initialised tiny Whisper, so no downloads are needed.
"""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from whisper_ml.config import TrainConfig  # noqa: E402
from whisper_ml.train import SpeechCollator, _checkpointing_kwarg, lora_target_modules  # noqa: E402


class _Tok:
    pad_token_id = 0

    def pad(self, items, return_tensors):
        n = max(len(i["input_ids"]) for i in items)
        ids = torch.tensor([i["input_ids"] + [0] * (n - len(i["input_ids"])) for i in items])
        mask = torch.tensor([[1] * len(i["input_ids"]) + [0] * (n - len(i["input_ids"])) for i in items])
        return transformers.BatchEncoding({"input_ids": ids, "attention_mask": mask})


class _Proc:
    def __init__(self):
        self.feature_extractor = transformers.WhisperFeatureExtractor()
        self.tokenizer = _Tok()


def _tiny_model():
    cfg = transformers.WhisperConfig(
        vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64, decoder_start_token_id=1,
        pad_token_id=0, eos_token_id=2, max_target_positions=32,
    )  # fmt: skip
    return transformers.WhisperForConditionalGeneration(cfg)


def test_collator_extracts_features_and_masks_labels():
    feats = [
        {"audio": {"array": np.zeros(16000, dtype=np.float32), "sampling_rate": 16000}, "labels": [1, 5, 6, 2]},
        {"audio": {"array": np.zeros(8000, dtype=np.float32), "sampling_rate": 16000}, "labels": [1, 7, 2]},
    ]
    batch = SpeechCollator(_Proc(), decoder_start_token_id=1)(feats)
    assert batch["input_features"].shape == (2, 80, 3000)
    assert batch["labels"].tolist() == [[5, 6, 2], [7, 2, -100]]


def test_lora_targets_exist_and_forward_backward_runs():
    cfg = TrainConfig()
    model = peft.get_peft_model(
        _tiny_model(), peft.LoraConfig(r=4, lora_alpha=8, target_modules=cfg.lora_targets, bias="none")
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0 < trainable < sum(p.numel() for p in model.parameters())
    out = model(input_features=torch.randn(2, 80, 3000), labels=torch.tensor([[5, 6, 2], [7, 2, -100]]))
    out.loss.backward()
    merged = model.merge_and_unload()
    assert isinstance(merged, transformers.WhisperForConditionalGeneration)


def test_training_arguments_are_valid(tmp_path):
    cfg = TrainConfig()
    transformers.Seq2SeqTrainingArguments(
        output_dir=str(tmp_path), eval_strategy="steps", eval_steps=cfg.eval_steps, save_steps=cfg.save_steps,
        predict_with_generate=True, load_best_model_at_end=True, metric_for_best_model="wer",
        greater_is_better=False, remove_unused_columns=False, label_names=["labels"], report_to=[],
        generation_max_length=cfg.generation_max_length,
        **_checkpointing_kwarg(transformers.Seq2SeqTrainingArguments, True),
    )  # fmt: skip


def test_trainer_runs_two_steps_with_lora(tmp_path):
    from datasets import Dataset

    rows = [{"audio": {"array": np.random.randn(16000).astype(np.float32), "sampling_rate": 16000},
             "labels": [1, 5, 6, 2]} for _ in range(4)]  # fmt: skip
    model = peft.get_peft_model(
        _tiny_model(), peft.LoraConfig(r=4, lora_alpha=8, target_modules=TrainConfig().lora_targets, bias="none")
    )
    args = transformers.Seq2SeqTrainingArguments(
        output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=2, report_to=[],
        remove_unused_columns=False, label_names=["labels"], use_cpu=True, save_strategy="no",
    )  # fmt: skip
    trainer = transformers.Seq2SeqTrainer(
        model=model, args=args, train_dataset=Dataset.from_list(rows),
        data_collator=SpeechCollator(_Proc(), decoder_start_token_id=1),
    )  # fmt: skip
    assert trainer.train().global_step == 2


def test_frozen_encoder_gets_no_lora_and_no_gradients():
    cfg = TrainConfig()
    assert cfg.freeze_encoder
    model = peft.get_peft_model(
        _tiny_model(), peft.LoraConfig(r=4, lora_alpha=8, target_modules=lora_target_modules(cfg), bias="none")
    )
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(".decoder." in n for n in trainable)
    assert any("encoder_attn" in n for n in trainable) and any("fc1" in n for n in trainable)
    out = model(input_features=torch.randn(2, 80, 3000), labels=torch.tensor([[5, 6, 2], [7, 2, -100]]))
    out.loss.backward()
    enc = model.base_model.model.model.encoder
    assert all(p.grad is None for p in enc.parameters())


def test_unfrozen_targets_are_plain_names():
    cfg = TrainConfig(freeze_encoder=False)
    assert lora_target_modules(cfg) == cfg.lora_targets
