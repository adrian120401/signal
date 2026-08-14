from __future__ import annotations


class PhraseBuilder:
    def __init__(self) -> None:
        self._words: list[str] = []

    @property
    def words(self) -> tuple[str, ...]:
        return tuple(self._words)

    @property
    def text(self) -> str:
        return " ".join(self._words)

    def add(self, word: str) -> None:
        cleaned = word.strip()
        if cleaned:
            self._words.append(cleaned)

    def remove_last(self) -> str | None:
        return self._words.pop() if self._words else None

    def clear(self) -> None:
        self._words.clear()

