"""Word-list loading and validation."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

from .types import Query

ENGLISH_ALPHABET: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
ARABIC_ALPHABET: tuple[str, ...] = tuple("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
ARABIC_MARKS = {chr(code) for code in range(0x064B, 0x0653)}
TATWEEL = "\u0640"


class WordListError(ValueError):
    """Raised when a word list violates the project contract."""


def _alphabet(language: str) -> tuple[str, ...]:
    if language == "en":
        return ENGLISH_ALPHABET
    if language == "ar":
        return ARABIC_ALPHABET
    raise WordListError(f"unsupported language: {language!r}")


def normalize_word(text: str, language: str = "en") -> str:
    """Normalize one word without changing its logical character order."""
    text = text.strip()
    if language == "en":
        text = text.upper()
        if not text or any(ch not in ENGLISH_ALPHABET for ch in text):
            raise WordListError("English words must contain ASCII letters only")
        return text
    if language == "ar":
        text = unicodedata.normalize("NFC", text)
        text = text.replace(TATWEEL, "")
        text = "".join(ch for ch in text if ch not in ARABIC_MARKS)
        if not text or any(ch not in ARABIC_ALPHABET for ch in text):
            raise WordListError("Arabic words must use the 28-letter alphabet only")
        return text
    raise WordListError(f"unsupported language: {language!r}")


def parse_word_lines(
    lines: Iterable[str],
    *,
    language: str = "en",
    min_count: int = 5,
    max_count: int = 10,
) -> tuple[Query, ...]:
    """Parse lines, preserving order and duplicate entries.

    Empty lines are ignored.  A line number is attached to every validation
    error so the user can repair the source file quickly.
    """
    queries: list[Query] = []
    for line_number, raw in enumerate(lines, start=1):
        text = raw.strip()
        if not text:
            continue
        try:
            normalized = normalize_word(text, language)
        except WordListError as exc:
            raise WordListError(f"line {line_number}: {exc}") from exc
        queries.append(Query(id=len(queries), text=normalized))
    if len(queries) < min_count or len(queries) > max_count:
        raise WordListError(
            f"expected {min_count}..{max_count} words, found {len(queries)}"
        )
    return tuple(queries)


def load_words(
    path: str | Path,
    *,
    language: str = "en",
    min_count: int = 5,
    max_count: int = 10,
) -> tuple[Query, ...]:
    """Load a UTF-8 word list (BOM tolerated), one entry per line."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise WordListError(f"word list not found: {path}") from exc
    except UnicodeError as exc:
        raise WordListError(f"word list must be valid UTF-8: {path}") from exc
    except OSError as exc:
        raise WordListError(f"cannot read word list {path}: {exc}") from exc
    return parse_word_lines(
        text.splitlines(),
        language=language,
        min_count=min_count,
        max_count=max_count,
    )


def words_text(queries: Sequence[Query]) -> str:
    return "\n".join(query.text for query in queries) + "\n"
