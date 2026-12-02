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


def pending_jobs(results: dict, models: list[str], splits: list[str]) -> list[tuple[str, str]]:
    """(model, split) pairs not yet in results - lets an interrupted evaluation resume."""
    done = results.get("models", {})
    return [(m, sp) for m in models for sp in splits if sp not in done.get(m, {})]


def transcribe(  # pragma: no cover
    model_id: str, dataset, batch_size: int = 16, language: str = "malayalam", log_every: int = 8
) -> list[str]:
    import time

    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    # chunk_length_s: FLEURS has clips over 30 s; without chunking they break batching (and truncating them
    # would drop speech that is still in the reference). Clips of 30 s or less form a single chunk, unchanged.
    asr = pipeline("automatic-speech-recognition", model=model_id, device=device, dtype=dtype, chunk_length_s=30)
    kwargs = {"language": language, "task": "transcribe"}
    n, chunk, out, t0 = len(dataset), batch_size * log_every, [], time.time()
    for i in range(0, n, chunk):
        part = dataset.select(range(i, min(i + chunk, n)))
        audio = [{"raw": a["array"], "sampling_rate": a["sampling_rate"]} for a in part["audio"]]
        out += [o["text"] for o in asr(audio, batch_size=batch_size, generate_kwargs=kwargs)]
        rate = len(out) / (time.time() - t0)
        print(f"[eval]   {len(out)}/{n} clips, {rate:.2f}/s, ~{(n - len(out)) / rate / 60:.0f} min left", flush=True)
    return out


def run_evaluation(  # pragma: no cover - needs GPU stack and datasets
    models: list[str],
    data_cfg=None,
    splits: list[str] | tuple[str, ...] = ("test", "test_fleurs"),
    batch_size: int = 16,
    out: str | Path = "results.json",
) -> dict:
    """Evaluate each model on each split, saving `out` after every job and skipping jobs already in it."""
    from .data import DataConfig, load_splits

    out = Path(out)
    results: dict = json.loads(out.read_text()) if out.exists() else {"models": {}}
    jobs = pending_jobs(results, list(models), list(splits))
    if not jobs:
        print(f"[eval] all results already in {out}")
        return results
    ds = load_splits(data_cfg or DataConfig())
    for model_id, split in jobs:
        if split not in ds:
            continue
        print(f"[eval] {model_id} on {split} ({len(ds[split])} clips)", flush=True)
        refs = list(ds[split]["sentence"])
        hyps = transcribe(model_id, ds[split], batch_size)
        entry = {
            "n": len(refs),
            "scores": summarize(refs, hyps),
            "examples": [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps, strict=True))[:10]],
        }
        results["models"].setdefault(model_id, {})[split] = entry
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2))  # save after every job
        m = entry["scores"]["malayalam"]
        print(f"[eval] {model_id} {split}: WER {m['wer']['value']} CER {m['cer']['value']} -> saved", flush=True)
    print(f"[eval] wrote {out}")
    return results


def main(argv: list[str] | None = None) -> None:  # pragma: no cover
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, help="model id or path; repeatable")
    p.add_argument("--splits", nargs="+", default=["test", "test_fleurs"])
    p.add_argument("--max-samples", type=int)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", default="results.json")
    args = p.parse_args(argv)

    from .data import DataConfig

    run_evaluation(args.model, DataConfig(max_eval_samples=args.max_samples), args.splits, args.batch_size, args.out)


if __name__ == "__main__":  # pragma: no cover
    main()
