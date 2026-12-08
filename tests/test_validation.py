import pytest

from validation import ValidationError, clean_name, clean_school_id, format_school_id


@pytest.mark.parametrize("raw, expected", [
    ("", ""), ("2", "2"), ("25", "25-"), ("250", "25-0"), ("2504", "25-04"), ("250448", "25-0448-"),
    ("2504481", "25-0448-1"), ("250448810", "25-0448-810"), ("25-0448-810", "25-0448-810"),
    ("2504488101234", "25-0448-810"), ("a2b5c", "25-"), ("abc", ""), ("25 04 48", "25-0448-"),
])
def test_format_school_id_adds_dashes_as_digits_arrive(raw, expected):
    assert format_school_id(raw) == expected


@pytest.mark.parametrize("raw", ["25-0448-810", "250448810", " 25-0448-810 ", "2-50448-810", "25-0448810"])
def test_valid_school_ids_are_stored_in_one_standard_format(raw):
    assert clean_school_id(raw) == "25-0448-810"


@pytest.mark.parametrize("raw, text", [
    ("", "Enter"), ("   ", "Enter"), ("25-0448-81", "9 digits"), ("25-0448-8100", "9 digits"),
    ("25-0448-81A", "numbers"), ("AB-0448-810", "numbers"), ("25_0448_810", "numbers"), ("25.0448.810", "numbers"),
    ("--", "9 digits"),
])
def test_invalid_school_ids(raw, text):
    with pytest.raises(ValidationError, match=text):
        clean_school_id(raw)


@pytest.mark.parametrize("raw, expected", [
    ("Juan Dela Cruz", "Juan Dela Cruz"), ("  Maria   Santos ", "Maria Santos"),
    ("Pe\u00f1a \u00d1and\u00fa Jos\u00e9", "Pe\u00f1a \u00d1and\u00fa Jos\u00e9"), ("Li Na", "Li Na"),
])
def test_valid_names_letters_and_spaces_only(raw, expected):
    assert clean_name(raw) == expected


@pytest.mark.parametrize("raw, text", [
    ("", "Enter"), ("   ", "Enter"), ("A", "too short"), ("Juan2", "letters"), ("Juan_Cruz", "letters"),
    ("Juan-Cruz", "letters"), ("Jr.", "letters"), ("Juan\tCruz!", "letters"), ("1234", "letters"),
    ("x" * 101, "too long"),
])
def test_invalid_names(raw, text):
    with pytest.raises(ValidationError, match=text):
        clean_name(raw)
