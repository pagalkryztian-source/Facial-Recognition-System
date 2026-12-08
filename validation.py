"""Input rules for student records (shared by registration and Manage Students)."""
import re


class ValidationError(ValueError):
    pass


SCHOOL_ID_EXAMPLE = "25-0448-810"
_GROUPS = (2, 4, 3)                     # NN-NNNN-NNN


def format_school_id(raw: str) -> str:
    """Digits only, grouped 2-4-3 with automatic dashes. A dash appears as soon as a group is full."""
    digits = re.sub(r"\D", "", raw)[:sum(_GROUPS)]
    parts, i = [], 0
    for g in _GROUPS:
        if i >= len(digits):
            break
        parts.append(digits[i:i + g])
        i += g
    out = "-".join(parts)
    if len(digits) in (_GROUPS[0], _GROUPS[0] + _GROUPS[1]):
        out += "-"
    return out


def clean_name(raw: str) -> str:
    name = " ".join(raw.split())
    if not name:
        raise ValidationError("Enter the student's full name.")
    if any(not (c.isalpha() or c == " ") for c in name):
        raise ValidationError("The name can only contain letters and spaces.")
    if len(name) < 2:
        raise ValidationError("The name is too short.")
    if len(name) > 100:
        raise ValidationError("The name is too long (100 letters at most).")
    return name


def clean_school_id(raw: str) -> str:
    text = raw.strip()
    if not text:
        raise ValidationError("Enter the School ID number.")
    if not re.fullmatch(r"[0-9-]+", text):
        raise ValidationError("The School ID can only contain numbers.")
    digits = text.replace("-", "")
    if len(digits) != sum(_GROUPS):
        raise ValidationError(f"The School ID needs 9 digits, like {SCHOOL_ID_EXAMPLE}.")
    return f"{digits[:2]}-{digits[2:6]}-{digits[6:]}"
