"""Render the Hugging Face model card from a results.json produced by evaluate.py.

    python -m whisper_ml.model_card results.json --model outputs/.../final \
        --baseline openai/whisper-large-v3-turbo --repo-id Suhail1011/whisper-large-v3-turbo-malayalam > README.md

Only numbers present in results.json are reported; nothing is hard-coded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SPLIT_NAMES = {"test": "IMaSC (held-out speakers)", "test_fleurs": "FLEURS ml_in test"}


def _fmt(r: dict) -> str:
    return f"{r['value']:.2f} [{r['low']:.2f}–{r['high']:.2f}]"


def _model_index(repo_id: str, base: str, model: dict) -> str:
    lines = ["model-index:", f"- name: {repo_id.split('/')[-1]}", "  results:"]
    for split, data in model.items():
        m = data["scores"]["malayalam"]
        ds_type = "thennal/IMaSC" if split == "test" else "google/fleurs"
        lines += [
            "  - task: {type: automatic-speech-recognition, name: Speech Recognition}",
            f"    dataset: {{type: {ds_type}, name: {SPLIT_NAMES.get(split, split)}, split: test}}",
            "    metrics:",
            f"    - {{type: wer, value: {m['wer']['value']}, name: WER (Malayalam-normalized)}}",
            f"    - {{type: cer, value: {m['cer']['value']}, name: CER (Malayalam-normalized)}}",
        ]
    return "\n".join(lines)


def render(results: dict, model: str, baseline: str | None, repo_id: str, base_model: str) -> str:
    models = results["models"]
    ours = models[model]
    rows = []
    for split in ours:
        for name, label in [(baseline, f"`{baseline}` (zero-shot)"), (model, "**this model**")]:
            if name and split in models.get(name, {}):
                s = models[name][split]["scores"]
                n = models[name][split].get("n")
                test_set = SPLIT_NAMES.get(split, split) + (f" (n={n})" if n else "")
                rows.append(
                    f"| {test_set} | {label} | {_fmt(s['malayalam']['wer'])} | "
                    f"{_fmt(s['malayalam']['cer'])} | {_fmt(s['raw']['wer'])} | {_fmt(s['whisper_basic']['wer'])} |"
                )
    examples = ours.get("test", next(iter(ours.values())))["examples"][:3]
    ex_md = "\n".join(f"- ref: {e['ref']}\n  hyp: {e['hyp']}" for e in examples)

    return f"""---
language: [ml]
license: apache-2.0
base_model: {base_model}
datasets: [thennal/IMaSC, google/fleurs]
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags: [whisper, malayalam, asr, lora, peft]
{_model_index(repo_id, base_model, ours)}
---

# {repo_id.split("/")[-1]}

`{base_model}` fine-tuned with LoRA on Malayalam speech (IMaSC), merged into
the base weights so it loads like any Whisper checkpoint.

Training code, evaluation and the notebook to reproduce this model:
https://github.com/suhail1011/whisper-malayalam

## Results

Corpus-level WER / CER in %, with 95% bootstrap confidence intervals over
utterances. IMaSC test speakers were **never seen in training** (speaker-disjoint
split); FLEURS is out-of-domain read speech.

| Test set | Model | WER (ml-norm) | CER (ml-norm) | WER (raw) | WER (Whisper basic norm) |
|---|---|---|---|---|---|
{chr(10).join(rows)}

**Why three WER columns?** Whisper's `BasicTextNormalizer` replaces every
combining mark with a space. Malayalam vowel signs, virama and anusvara are
combining marks, so that normalizer splits words into fragments and produces
misleadingly low WER. The *ml-norm* column uses a Malayalam-aware normalizer
(NFC, chillu unification, ZWJ/ZWNJ removal, punctuation) and is the number to
compare. The Whisper-basic column is shown only so results can be compared with
model cards that used it.

## Usage

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="{repo_id}")
print(asr("audio.wav", generate_kwargs={{"language": "malayalam", "task": "transcribe"}})["text"])
```

## Sample outputs (IMaSC test)

{ex_md}

## Training

- Data: IMaSC (CC-BY-SA-4.0, ~50 h, 8 speakers); speaker-disjoint train/validation/test.
- Method: LoRA (r=32, alpha=64) on the decoder's attention and MLP projections, audio encoder
  frozen, fp16 mixed precision, adapters merged after training.
- Hardware: a single free-tier Colab T4.

## Limitations

- IMaSC is read speech from a small number of speakers; expect higher error on
  conversational, noisy or code-mixed (Manglish) audio.
- Numbers, English loanwords and proper nouns are frequent error sources.

## Acknowledgements

IMaSC by Thennal D K et al.; FLEURS by Google. Prior Malayalam Whisper work
includes `thennal/whisper-medium-ml` and `smcproject/Malwhisper-v1-medium`.
"""


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--model", required=True)
    p.add_argument("--baseline")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    args = p.parse_args(argv)
    results = json.loads(Path(args.results).read_text())
    print(render(results, args.model, args.baseline, args.repo_id, args.base_model))


if __name__ == "__main__":
    main()
