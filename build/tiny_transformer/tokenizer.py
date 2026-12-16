"""A byte-level tokenizer: text and integer token ids are inverses."""
from __future__ import annotations

from collections.abc import Iterable


class ByteTokenizer:
    """Encode UTF-8 text as bytes, one byte per token.

    A fixed vocabulary of 256 tokens means there are no unknown tokens and no
    tokenizer training step. The cost is that a sequence can be longer than a
    word- or subword-level tokenizer would produce.
    """

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Iterable[int], errors: str = "strict") -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors=errors)

