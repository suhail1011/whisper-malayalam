import pytest

from whisper_ml.data import speaker_split
from whisper_ml.evaluate import pending_jobs, summarize
from whisper_ml.model_card import render


def test_speaker_split_is_disjoint_and_deterministic():
    speakers = [f"s{i % 8}" for i in range(100)]
    train, valid, test = speaker_split(speakers)
    assert len(train) == 6 and len(valid) == 1 and len(test) == 1
    assert not (train & valid) and not (train & test) and not (valid & test)
    assert speaker_split(list(reversed(speakers))) == (train, valid, test)


def test_speaker_split_explicit():
    train, valid, test = speaker_split(["a", "b", "c"], test=["a"], valid=["b"])
    assert (train, valid, test) == ({"c"}, {"b"}, {"a"})


def test_speaker_split_needs_training_speakers():
    with pytest.raises(ValueError):
        speaker_split(["a", "b"])


def _results():
    refs = ["മലയാളം ഭാഷ", "ഇത് ഒരു വാക്യം"]

    def split(hyps):
        examples = [{"ref": r, "hyp": h} for r, h in zip(refs, hyps, strict=True)]
        return {"scores": summarize(refs, hyps, n_resamples=20), "examples": examples}

    return {
        "models": {
            "ours": {"test": split(refs), "test_fleurs": split(["മലയാളം ഭാഷ", "ഇത് ഒരു"])},
            "base": {"test": split(["മലയാലം ബാഷ", "ഇത് ഒരു വാക്യം"])},
        }
    }


def test_summarize_has_three_normalizers():
    s = _results()["models"]["base"]["test"]["scores"]
    assert set(s) == {"raw", "malayalam", "whisper_basic"}
    assert s["malayalam"]["wer"]["value"] == 40.0


def test_model_card_uses_only_reported_numbers():
    card = render(_results(), "ours", "base", "Suhail1011/whisper-ml", "openai/whisper-large-v3-turbo")
    assert card.startswith("---\nlanguage: [ml]")
    assert "model-index:" in card
    assert "**this model**" in card and "`base` (zero-shot)" in card
    assert "0.00 [0.00–0.00]" in card  # perfect hypotheses on IMaSC test
    assert "40.00" in card
    assert "FLEURS ml_in test" in card


def test_pending_jobs_resumes():
    results = {"models": {"a": {"test": {}}}}
    assert pending_jobs(results, ["a", "b"], ["test", "test_fleurs"]) == [
        ("a", "test_fleurs"),
        ("b", "test"),
        ("b", "test_fleurs"),
    ]
    assert pending_jobs({}, ["a"], ["test"]) == [("a", "test")]


def test_preliminary_card_has_only_validation_numbers():
    val = {"wer": 47.46, "cer": 7.882, "n": 500, "speaker": "Sonu"}
    card = render(None, "m", None, "Suhail1011/whisper-ml", "openai/whisper-large-v3-turbo", validation=val)
    assert "Preliminary" in card and "47.46" in card and "7.88" in card and "n=500" in card
    assert "model-index" not in card and "Sample outputs" not in card
    assert card.startswith("---\nlanguage: [ml]") and "\n---\n\n# whisper-ml" in card
    with pytest.raises(ValueError):
        render(None, "m", None, "a/b", "c")


def test_card_notes_and_training_section():
    args = (_results(), "ours", "base", "me/m", "openai/whisper-small")
    card = render(*args, notes=["**Note.** First note."], training_md="- Trained by a pipeline.")
    assert "**Note.** First note." in card
    assert "- Trained by a pipeline." in card and "Colab T4" not in card
    assert "Colab T4" in render(*args)
