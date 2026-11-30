import pytest

from whisper_ml.metrics import bootstrap_rate, edit_distance, rates, score, utterance_counts
from whisper_ml.normalize import normalize_malayalam


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], ["a"]) == 1
    assert edit_distance(["a", "b"], ["a", "b"]) == 0


def test_corpus_wer_is_weighted_by_length():
    refs = ["a b c d", "e"]
    hyps = ["a b c d", "x"]
    assert rates(refs, hyps)["wer"] == pytest.approx(1 / 5)


def test_cer_ignores_spaces():
    assert rates(["ab cd"], ["abcd"])["cer"] == 0.0


def test_malayalam_normalizer_removes_spurious_errors():
    refs = ["അവൻ വന്നു."]
    hyps = ["അവന്‍ വന്നു"]
    assert rates(refs, hyps)["wer"] > 0
    assert rates(refs, hyps, normalize_malayalam)["wer"] == 0


def test_bootstrap_ci_contains_point_estimate():
    counts = utterance_counts(["a b", "c d", "e f", "g h"] * 5, ["a b", "c x", "e f", "y z"] * 5, "word")
    r = bootstrap_rate(counts, n_resamples=200)
    assert r.low <= r.value <= r.high
    assert r.n_utterances == 20
    assert r.as_percent()["value"] == pytest.approx(37.5)


def test_bootstrap_is_deterministic():
    counts = [(1, 3), (0, 4), (2, 2)]
    assert bootstrap_rate(counts, 100, seed=1) == bootstrap_rate(counts, 100, seed=1)


def test_empty_and_mismatch():
    assert bootstrap_rate([]).value == 0.0
    with pytest.raises(ValueError):
        utterance_counts(["a"], [], "word")
    with pytest.raises(ValueError):
        utterance_counts(["a"], ["a"], "phoneme")


def test_score_returns_both_metrics():
    s = score(["a b"], ["a c"], n_resamples=10)
    assert set(s) == {"wer", "cer"}
    assert s["wer"].value == 0.5
