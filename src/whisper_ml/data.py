"""Dataset loading and splitting.

Primary corpus: IMaSC (thennal/IMaSC, CC-BY-SA-4.0, ~50 h, 8 speakers).
Out-of-domain test: FLEURS Malayalam (google/fleurs, config ``ml_in``).

IMaSC ships without an official split, so we hold out whole *speakers* for
validation and test. A random utterance split leaks speaker identity and
inflates scores; a speaker-disjoint split measures generalisation.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

SAMPLING_RATE = 16_000


@dataclass
class DataConfig:
    imasc_id: str = "thennal/IMaSC"
    imasc_text_column: str = "text"
    imasc_speaker_column: str = "speaker"
    fleurs_id: str = "google/fleurs"
    fleurs_config: str = "ml_in"
    fleurs_text_column: str = "transcription"
    test_speakers: list[str] = field(default_factory=list)  # empty -> choose deterministically
    valid_speakers: list[str] = field(default_factory=list)
    max_train_samples: int | None = None
    max_eval_samples: int | None = None


def speaker_split(
    speakers: Iterable[str],
    n_test: int = 1,
    n_valid: int = 1,
    test: list[str] | None = None,
    valid: list[str] | None = None,
) -> tuple[set[str], set[str], set[str]]:
    """Deterministic speaker-disjoint split -> (train, valid, test) speaker sets."""
    uniq = sorted(set(speakers))
    test_s = set(test or uniq[-n_test:])
    remaining = [s for s in uniq if s not in test_s]
    valid_s = set(valid or remaining[-n_valid:])
    train_s = set(remaining) - valid_s
    if not train_s:
        raise ValueError("speaker split leaves no training speakers")
    if (test_s & valid_s) or (train_s & (test_s | valid_s)):
        raise ValueError("speaker sets overlap")
    return train_s, valid_s, test_s


def load_splits(cfg: DataConfig):  # pragma: no cover - needs network + datasets
    """Return a DatasetDict with train / validation / test (IMaSC) and test_fleurs."""
    from datasets import Audio, DatasetDict, load_dataset

    ds = load_dataset(cfg.imasc_id, split="train")
    ds = ds.rename_column(cfg.imasc_text_column, "sentence")
    train_s, valid_s, test_s = speaker_split(
        ds[cfg.imasc_speaker_column], test=cfg.test_speakers, valid=cfg.valid_speakers
    )
    col = cfg.imasc_speaker_column
    splits = {
        "train": ds.filter(lambda s: s in train_s, input_columns=col),
        "validation": ds.filter(lambda s: s in valid_s, input_columns=col),
        "test": ds.filter(lambda s: s in test_s, input_columns=col),
    }
    try:
        fl = load_dataset(cfg.fleurs_id, cfg.fleurs_config, split="test")
        splits["test_fleurs"] = fl.rename_column(cfg.fleurs_text_column, "sentence")
    except Exception as exc:  # FLEURS is optional; IMaSC alone is enough to train
        print(f"[data] FLEURS unavailable, skipping out-of-domain test: {exc}")

    out = DatasetDict()
    for name, split in splits.items():
        split = split.select_columns(["audio", "sentence"]).cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
        limit = cfg.max_train_samples if name == "train" else cfg.max_eval_samples
        if limit:
            split = split.shuffle(seed=42).select(range(min(limit, len(split))))
        out[name] = split
    print(f"[data] speakers  train={sorted(train_s)} valid={sorted(valid_s)} test={sorted(test_s)}")
    return out
