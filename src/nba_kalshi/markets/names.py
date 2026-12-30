"""Match player names between Kalshi and the NBA, which spell some differently."""

from __future__ import annotations

import unicodedata

SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def name_key(name: str) -> str:
    """'Nikola Jokić' -> 'nikola jokic'; 'Bobby Portis Jr.' -> 'bobby portis'."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = plain.replace(".", "").replace("'", "").replace("-", " ").split()
    if len(words) > 2 and words[-1] in SUFFIXES:
        words.pop()
    return " ".join(words)
