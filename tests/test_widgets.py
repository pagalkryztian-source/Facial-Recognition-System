import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QValidator
from PySide6.QtTest import QTest

from ui.widgets import NameEdit, SchoolIdEdit


@pytest.fixture
def idedit(qapp):
    e = SchoolIdEdit()
    e.show()
    return e


def type_keys(widget, text):
    for ch in text:
        QTest.keyClick(widget, ch)
    return widget.text()


def test_dashes_appear_by_themselves_while_typing(idedit):
    seen = []
    for ch in "250448810":
        QTest.keyClick(idedit, ch)
        seen.append(idedit.text())
    assert seen == ["2", "25-", "25-0", "25-04", "25-044", "25-0448-", "25-0448-8", "25-0448-81", "25-0448-810"]


def test_only_numbers_are_accepted_and_it_stops_at_nine_digits(idedit):
    assert type_keys(idedit, "ab2c5!d-0.4_4 8") == "25-0448-"
    idedit.clear()
    assert type_keys(idedit, "2504488101234567") == "25-0448-810"


def test_pasting_or_typing_with_dashes_gives_the_same_result(idedit):
    assert type_keys(idedit, "25-0448-810") == "25-0448-810"
    idedit.clear()
    idedit.insert("250448810")
    assert idedit.text() == "25-0448-810"


def test_backspace_removes_the_dash_and_the_digit_before_it(idedit):
    type_keys(idedit, "25044")
    assert idedit.text() == "25-044"
    QTest.keyClick(idedit, Qt.Key_Backspace)
    assert idedit.text() == "25-04"
    QTest.keyClick(idedit, Qt.Key_Backspace)
    assert idedit.text() == "25-0"
    QTest.keyClick(idedit, Qt.Key_Backspace)
    assert idedit.text() == "25-"
    QTest.keyClick(idedit, Qt.Key_Backspace)
    assert idedit.text() == "2"                 # right after the automatic dash: dash and the 5 go together
    QTest.keyClick(idedit, Qt.Key_Backspace)
    assert idedit.text() == ""


def test_editing_in_the_middle_keeps_the_format_and_the_cursor(idedit):
    type_keys(idedit, "250448810")
    for _ in range(6):
        QTest.keyClick(idedit, Qt.Key_Left)
    QTest.keyClick(idedit, Qt.Key_Backspace)                 # delete a digit inside the middle group
    digits = "".join(c for c in idedit.text() if c.isdigit())
    assert len(digits) == 8 and idedit.text() == "25-0488-10"


def test_a_stored_id_is_shown_in_the_standard_format(idedit):
    idedit.set_school_id("283274741")
    assert idedit.text() == "28-3274-741"
    idedit.set_school_id("S-1")
    assert idedit.text() == "S-1"                  # an old odd ID is shown as it is, and fails validation on save


def test_name_field_blocks_everything_but_letters_and_spaces(qapp):
    e = NameEdit()
    e.show()
    assert type_keys(e, "Juan123 Dela_Cruz!-.") == "Juan DelaCruz"


@pytest.mark.parametrize("text, ok", [
    ("Juan Dela Cruz", True), ("Pe\u00f1a \u00d1and\u00fa Jos\u00e9", True), ("\u5f20\u4f1f", True),
    ("Juan2", False), ("Juan_", False), ("Jr.", False), ("a-b", False),
])
def test_name_validator_accepts_any_language_letters_only(qapp, text, ok):
    edit = NameEdit()                                # keep a reference: the validator belongs to it
    state = edit.validator().validate(text, 0)[0]
    assert (state == QValidator.State.Acceptable) is ok
