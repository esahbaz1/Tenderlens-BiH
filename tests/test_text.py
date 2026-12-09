from tenderlens.text import normalize_text


def test_cyrillic_to_latin_and_lowercase():
    assert normalize_text("Услуга прања службених возила") == "usluga pranja službenih vozila"


def test_punctuation_removed_numbers_kept():
    assert normalize_text("Lijekovi (bez albumina), lot 3") == "lijekovi bez albumina lot 3"


def test_non_string_and_empty():
    assert normalize_text(None) is None
    assert normalize_text("  ()  ") is None
