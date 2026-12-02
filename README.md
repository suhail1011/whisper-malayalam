# whisper-malayalam

[![CI](https://github.com/suhail1011/whisper-malayalam/actions/workflows/ci.yml/badge.svg)](https://github.com/suhail1011/whisper-malayalam/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhail1011/whisper-malayalam/blob/main/notebooks/train_colab.ipynb)

LoRA fine-tuning of `openai/whisper-large-v3-turbo` for Malayalam speech
recognition, trainable on a **free Colab T4**, with an evaluation setup that
reports numbers you can trust.

**Model:** [Suhail1011/whisper-large-v3-turbo-malayalam](https://huggingface.co/Suhail1011/whisper-large-v3-turbo-malayalam)

## Results

Test-set evaluation of the first run (2000 steps of decoder LoRA on a free Colab
T4, ~2.5 h) against zero-shot `whisper-large-v3-turbo`. Corpus-level %, Malayalam-aware
normalization, 95% bootstrap confidence intervals over utterances.

| Test set | Model | WER | CER |
|---|---|---|---|
| IMaSC, held-out speaker *Vidhya* (3242 clips) | zero-shot turbo | 130.93 [126.02–136.05] | 102.50 [100.53–104.83] |
| | **fine-tuned** | **44.87** [44.01–45.69] | **7.98** [7.77–8.19] |
| FLEURS `ml_in` test, out of domain (958 clips) | zero-shot turbo | 112.16 [110.07–114.85] | 97.44 [95.98–98.83] |
| | **fine-tuned** | **63.17** [61.88–64.38] | **20.33** [19.34–21.35] |

- The test speaker was never seen in training or used for checkpoint selection
  (validation used speaker *Sonu*: WER 47.46 / CER 7.88 at step 2000).
- Zero-shot error rates exceed 100% because the base model, even with
  `language="malayalam"` forced, often writes the speech phonetically in
  Devanagari script and sometimes repeats itself.
- With Whisper's `BasicTextNormalizer` the same fine-tuned outputs score
  WER 14.06 (IMaSC) and 28.79 (FLEURS): that normalizer splits Malayalam words at
  every vowel sign, so it makes WER look far lower than it is.
- Greedy decoding, fp16, batch size 8; FLEURS clips over 30 s are transcribed in
  30 s chunks. Full per-normalizer scores and sample transcripts: `results.json` on
  the [model page](https://huggingface.co/Suhail1011/whisper-large-v3-turbo-malayalam/blob/main/results.json).

## Why another Malayalam Whisper?

Several Malayalam Whisper fine-tunes already exist. This repo is about
**measuring them properly**, and about doing it cheaply:

1. **A Malayalam-aware text normalizer.** Whisper's `BasicTextNormalizer`
   replaces every Unicode combining mark with a space. Malayalam vowel signs
   (ാ ി ീ ...), virama (്) and anusvara (ം) are combining marks, so the
   normalizer shreds each word into fragments, and WER computed on that output
   looks far better than it really is. `whisper_ml.normalize` handles NFC,
   legacy vs atomic chillu (ൻ ർ ൽ ൾ ൺ ൿ), ZWJ/ZWNJ, au-sign variants, digits and
   punctuation, and leaves the script intact.
2. **Speaker-disjoint splits.** IMaSC has 8 speakers and no official split. A
   random utterance split puts the same voices in train and test. Here whole
   speakers are held out for validation and test.
3. **Confidence intervals.** Every WER/CER is reported with a 95% bootstrap CI
   over utterances, so you can see when one model really beats another and when the gap is noise.
4. **Three views of every score:** raw, Malayalam-normalized (the headline), and
   Whisper-basic-normalized (only for comparison with other model cards).
5. **Out-of-domain check** on FLEURS `ml_in`.

## Quick start

```bash
uv sync --group dev && uv run pytest          # pure-Python core, no GPU needed
pip install -e ".[train]"
python -m whisper_ml.train --smoke            # 10 steps on whisper-tiny
python -m whisper_ml.train --hub-model-id <you>/whisper-large-v3-turbo-malayalam
python -m whisper_ml.evaluate --model outputs/whisper-large-v3-turbo-ml-lora/final \
    --model openai/whisper-large-v3-turbo --out results.json
python -m whisper_ml.model_card results.json --model outputs/whisper-large-v3-turbo-ml-lora/final \
    --baseline openai/whisper-large-v3-turbo --repo-id <you>/whisper-large-v3-turbo-malayalam > MODEL_CARD.md
```

Or open the Colab notebook above, which runs all of these steps.

The published card adds two notes kept in `card_notes/`; append
`--note-file card_notes/zero_shot.md --note-file card_notes/eval_setup.md` to reproduce it exactly.
For a scripted pipeline, `whisper_ml.train.train(cfg)` and `whisper_ml.evaluate.run_evaluation(...)` are
the same steps as Python functions, and `DataConfig(imasc_revision=..., fleurs_revision=...)` pins the
dataset commits.

## Layout

| Path | What |
|---|---|
| `src/whisper_ml/normalize.py` | Malayalam normalizer (+ a re-implementation of Whisper's basic normalizer, for comparison) |
| `src/whisper_ml/metrics.py` | WER/CER, corpus aggregation, bootstrap CIs (pure Python) |
| `src/whisper_ml/data.py` | IMaSC + FLEURS loading, speaker-disjoint split |
| `src/whisper_ml/train.py` | Decoder LoRA fine-tuning with `Seq2SeqTrainer` (frozen encoder); merges adapters at the end |
| `src/whisper_ml/evaluate.py` | Batch transcription and scoring of any number of checkpoints |
| `src/whisper_ml/model_card.py` | Generates the HF model card from `results.json` |
| `notebooks/train_colab.ipynb` | End-to-end Colab run |

## Training defaults

The encoder is frozen because backpropagating through its 32 layers made a T4 step
~15 s (about 8.5 h for 2000 steps). Decoder-only LoRA learns Malayalam text and
spelling while keeping the run within a free Colab session; `freeze_encoder=False`
in `TrainConfig` trains both.

| | |
|---|---|
| Base | `openai/whisper-large-v3-turbo` (809M) |
| Adapter | LoRA r=32, α=64 on the decoder's q/k/v/out (self- and cross-attention) and fc1/fc2; audio encoder frozen |
| Steps | 2000 × batch 16, lr 1e-4, fp16 |
| Data | IMaSC (~50 h, CC-BY-SA-4.0), 6 train / 1 valid / 1 test speakers |

## Prior work

- [`thennal/whisper-medium-ml`](https://huggingface.co/thennal/whisper-medium-ml): its card notes
  that Whisper normalization has major issues for Malayalam.
- [`smcproject/Malwhisper-v1-medium`](https://huggingface.co/smcproject/Malwhisper-v1-medium)
- IMaSC: Thennal D K et al., *IMaSC: ICFOSS Malayalam Speech Corpus* (2022).

## License

Code: MIT. The model inherits the terms of its training data (IMaSC is CC-BY-SA-4.0).
