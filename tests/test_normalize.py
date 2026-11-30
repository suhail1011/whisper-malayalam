from whisper_ml.normalize import VIRAMA, ZWJ, ZWNJ, normalize_malayalam, whisper_basic_normalize


def test_keeps_vowel_signs_intact():
    text = "മലയാളം ഭാഷ"
    assert normalize_malayalam(text) == text


def test_whisper_basic_normalizer_shreds_malayalam():
    # The reason this project has its own normalizer.
    shredded = whisper_basic_normalize("മലയാളം")
    assert shredded != "മലയാളം"
    assert len(shredded.split()) > 1


def test_legacy_chillu_equals_atomic():
    legacy = "അവ" + "ന" + VIRAMA + ZWJ  # അവൻ, pre-5.1 encoding
    atomic = "അവൻ"
    assert normalize_malayalam(legacy) == normalize_malayalam(atomic) == atomic


def test_all_legacy_chillus_mapped():
    for base in "ണനരലളക":
        out = normalize_malayalam(base + VIRAMA + ZWJ)
        assert len(out) == 1 and 0x0D7A <= ord(out) <= 0x0D7F


def test_zero_width_chars_removed():
    assert normalize_malayalam("ക" + ZWNJ + "ക") == "കക"


def test_punctuation_and_whitespace():
    assert normalize_malayalam("  ഇത്, ഒരു   വാക്യം!  ") == "ഇത് ഒരു വാക്യം"


def test_digits_and_latin():
    assert normalize_malayalam("൨൦൨൬ AI") == "2026 ai"
    assert normalize_malayalam("൨", map_digits=False) == "൨"


def test_nfc():
    # ൊ (o sign) as decomposed e-sign + aa-sign must equal the composed form.
    decomposed = "കൊ"
    composed = "കൊ"
    assert normalize_malayalam(decomposed) == normalize_malayalam(composed)


def test_au_sign_variants():
    assert normalize_malayalam("കൗ") == normalize_malayalam("കൌ")
