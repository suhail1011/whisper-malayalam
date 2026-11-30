"""WER / CER with corpus-level aggregation and bootstrap confidence intervals.

Pure Python so it can be unit-tested without the ML stack.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Levenshtein distance between two token sequences."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def _units(text: str, level: str) -> list[str]:
    if level == "word":
        return text.split()
    if level == "char":
        return list(text.replace(" ", ""))
    raise ValueError(f"unknown level {level!r}")


def utterance_counts(refs: Sequence[str], hyps: Sequence[str], level: str) -> list[tuple[int, int]]:
    """(errors, reference length) per utterance."""
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    out = []
    for r, h in zip(refs, hyps, strict=False):
        ru, hu = _units(r, level), _units(h, level)
        out.append((edit_distance(ru, hu), len(ru)))
    return out


def corpus_rate(counts: Sequence[tuple[int, int]]) -> float:
    errors = sum(e for e, _ in counts)
    total = sum(n for _, n in counts)
    return errors / total if total else 0.0


@dataclass
class RateWithCI:
    value: float
    low: float
    high: float
    n_utterances: int

    def as_percent(self) -> dict:
        return {k: (round(v * 100, 2) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def bootstrap_rate(
    counts: Sequence[tuple[int, int]], n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0
) -> RateWithCI:
    """Corpus rate with a percentile bootstrap CI, resampling utterances."""
    rng = random.Random(seed)
    n = len(counts)
    value = corpus_rate(counts)
    if n == 0:
        return RateWithCI(0.0, 0.0, 0.0, 0)
    stats = sorted(corpus_rate([counts[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    lo = stats[int((alpha / 2) * n_resamples)]
    hi = stats[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return RateWithCI(value, lo, hi, n)


def rates(refs: Sequence[str], hyps: Sequence[str], normalizer: Callable[[str], str] | None = None) -> dict[str, float]:
    """Plain corpus WER/CER (no bootstrap) - cheap enough for in-training eval."""
    if normalizer is not None:
        refs = [normalizer(r) for r in refs]
        hyps = [normalizer(h) for h in hyps]
    return {
        "wer": corpus_rate(utterance_counts(refs, hyps, "word")),
        "cer": corpus_rate(utterance_counts(refs, hyps, "char")),
    }


def score(
    refs: Sequence[str],
    hyps: Sequence[str],
    normalizer: Callable[[str], str] | None = None,
    n_resamples: int = 1000,
) -> dict[str, RateWithCI]:
    if normalizer is not None:
        refs = [normalizer(r) for r in refs]
        hyps = [normalizer(h) for h in hyps]
    return {
        "wer": bootstrap_rate(utterance_counts(refs, hyps, "word"), n_resamples),
        "cer": bootstrap_rate(utterance_counts(refs, hyps, "char"), n_resamples),
    }
