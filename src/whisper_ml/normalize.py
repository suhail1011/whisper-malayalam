"""Malayalam-aware text normalization for ASR scoring.

Whisper's ``BasicTextNormalizer`` replaces every character in Unicode category
``M*`` (combining marks) with a space. In Malayalam, vowel signs (ാ ി ീ ...),
the virama (്) and anusvara (ം) are all combining marks, so the "normalized"
text is shredded into fragments and WER becomes meaningless (it tends to look
much better than it is). This module normalizes only what should not count as
an error: Unicode form, legacy chillu encodings, zero-width joiners,
punctuation, and whitespace.
"""

from __future__ import annotations

import re
import unicodedata

VIRAMA = "്"
ZWJ = "‍"
ZWNJ = "‌"

# Pre-Unicode-5.1 chillus are written consonant + virama + ZWJ. Map them to
# the atomic chillu code points so both spellings compare equal.
LEGACY_CHILLU = {
    "ണ" + VIRAMA + ZWJ: "ൺ",  # ൺ
    "ന" + VIRAMA + ZWJ: "ൻ",  # ൻ
    "ര" + VIRAMA + ZWJ: "ർ",  # ർ
    "ല" + VIRAMA + ZWJ: "ൽ",  # ൽ
    "ള" + VIRAMA + ZWJ: "ൾ",  # ൾ
    "ക" + VIRAMA + ZWJ: "ൿ",  # ൿ
}

# Spelling variants that show up in scraped corpora. After NFC, a remaining
# bare au length mark is the reformed-orthography spelling of the au sign.
CANONICAL = {
    "ൗ": "ൌ",
}

MALAYALAM_DIGITS = {chr(0x0D66 + i): str(i) for i in range(10)}

_WS = re.compile(r"\s+")


def _strip_punctuation(text: str) -> str:
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("S"):
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def normalize_malayalam(text: str, *, map_digits: bool = True) -> str:
    """Normalize a transcript for WER/CER without destroying Malayalam script.

    Steps: NFC, legacy chillu -> atomic chillu, drop ZWJ/ZWNJ, unify
    look-alike signs, optional Malayalam->ASCII digits, punctuation and symbols
    to spaces, lowercase Latin, collapse whitespace.
    """
    text = unicodedata.normalize("NFC", text)
    for legacy, atomic in LEGACY_CHILLU.items():
        text = text.replace(legacy, atomic)
    text = text.replace(ZWJ, "").replace(ZWNJ, "")
    for src, dst in CANONICAL.items():
        text = text.replace(src, dst)
    if map_digits:
        text = "".join(MALAYALAM_DIGITS.get(ch, ch) for ch in text)
    text = _strip_punctuation(text).lower()
    return _WS.sub(" ", text).strip()


def whisper_basic_normalize(text: str) -> str:
    """Re-implementation of Whisper's BasicTextNormalizer core behaviour.

    Kept only to *demonstrate* the problem in tests and the model card; do not
    use it for scoring Malayalam.
    """
    text = unicodedata.normalize("NFKC", text.lower())
    text = "".join(" " if unicodedata.category(c)[0] in "MSP" else c for c in text)
    return _WS.sub(" ", text).strip()
