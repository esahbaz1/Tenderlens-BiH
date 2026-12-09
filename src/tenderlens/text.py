"""Normalizacija naziva nabavki: ćirilica -> latinica, mala slova, bez interpunkcije (brojevi ostaju)."""
from __future__ import annotations

import re

_CYR = {
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Ђ": "Đ", "Е": "E", "Ж": "Ž", "З": "Z", "И": "I",
    "Ј": "J", "К": "K", "Л": "L", "Љ": "Lj", "М": "M", "Н": "N", "Њ": "Nj", "О": "O", "П": "P", "Р": "R",
    "С": "S", "Т": "T", "Ћ": "Ć", "У": "U", "Ф": "F", "Х": "H", "Ц": "C", "Ч": "Č", "Џ": "Dž", "Ш": "Š",
}
_CYR.update({k.lower(): v.lower() for k, v in list(_CYR.items())})
_TABLE = str.maketrans(_CYR)
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")


def normalize_text(s) -> str | None:
    if not isinstance(s, str):
        return None
    s = s.translate(_TABLE).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None
