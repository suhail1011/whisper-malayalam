"""Evaluate one or more Whisper checkpoints on the held-out splits.

    python -m whisper_ml.evaluate --model outputs/.../final --model openai/whisper-large-v3-turbo \
        --out results.json

Writes per-model, per-split WER/CER (raw, Malayalam-normalized, and Whisper
BasicTextNormalizer for comparison) with 95% bootstrap CIs, plus a sample of
transcripts for qualitative inspection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import score
from .normalize import normalize_malayalam, whisper_basic_normalize

NORMALIZERS = {"raw": None, "malayalam": normalize_malayalam, "whisper_basic": whisper_basic_normalize}


def summarize(refs: list[str], hyps: list[str], n_resamples: int = 1000) -> dict:
    """Scores under each normalizer, as percentages."""
    out = {}
    for name, fn in NORMALIZERS.items():
        s = score(refs, hyps, fn, n_resamples=n_resamples)
        out[name] = {metric: r.as_percent() for metric, r in s.items()}
    return out


def transcribe(  # pragma: no cover
    model_id: str, dataset, batch_size: int = 16, language: str = "malayalam"
) -> list[str]:
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    asr = pipeline("automatic-speech-recognition", model=model_id, device=device, torch_dtype=dtype)
    kwargs = {"language": language, "task": "transcribe"}
    audio = [{"raw": a["array"], "sampling_rate": a["sampling_rate"]} for a in dataset["audio"]]
    return [o["text"] for o in asr(audio, batch_size=batch_size, generate_kwargs=kwargs)]


def main(argv: list[str] | None = None) -> None:  # pragma: no cover
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, help="model id or path; repeatable")
    p.add_argument("--splits", nargs="+", default=["test", "test_fleurs"])
    p.add_argument("--max-samples", type=int)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", default="results.json")
    args = p.parse_args(argv)

    from .data import DataConfig, load_splits

    ds = load_splits(DataConfig(max_eval_samples=args.max_samples))
    results: dict = {"models": {}}
    for model_id in args.model:
        per_split = {}
        for split in args.splits:
            if split not in ds:
                continue
            refs = list(ds[split]["sentence"])
            hyps = transcribe(model_id, ds[split], args.batch_size)
            per_split[split] = {
                "scores": summarize(refs, hyps),
                "examples": [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps, strict=False))[:10]],
            }
            m = per_split[split]["scores"]["malayalam"]
            print(f"[eval] {model_id} {split}: WER {m['wer']['value']} CER {m['cer']['value']}")
        results["models"][model_id] = per_split
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"[eval] wrote {args.out}")


if __name__ == "__main__":  # pragma: no cover
    main()
