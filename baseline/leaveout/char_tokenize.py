"""Pure-Python char tokenizer matching ``tensorflow.keras`` defaults.

``Tokenizer(char_level=True)`` + ``pad_sequences`` are the only TensorFlow pieces
the baseline driver needs. This shim removes the TensorFlow dependency so the
baselines can be re-trained in a PyTorch-only environment.

It reproduces ``tensorflow.keras`` 2.21 on the e_coli_core / iMM904 / iML1515 gene
amino-acid and SMILES corpora: same ``word_index``, sequences and padded arrays
(lowercasing on; filters not applied in char_level mode; count-descending sort
with stable first-seen tie-break).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable, Sequence

import numpy as np


class CharTokenizer:
    """Match ``tensorflow.keras.preprocessing.text.Tokenizer(char_level=True)``."""

    def __init__(self, lower: bool = True) -> None:
        self.lower = lower
        self.word_index: dict[str, int] = {}

    def fit_on_texts(self, texts: Iterable[str]) -> None:
        counts: OrderedDict[str, int] = OrderedDict()
        for text in texts:
            if self.lower:
                text = text.lower()
            for ch in text:
                counts[ch] = counts.get(ch, 0) + 1
        # Keras sorts by count descending only; ties keep first-seen order.
        ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        self.word_index = {ch: index + 1 for index, (ch, _) in enumerate(ordered)}

    def texts_to_sequences(self, texts: Iterable[str]) -> list[list[int]]:
        sequences: list[list[int]] = []
        for text in texts:
            if self.lower:
                text = text.lower()
            sequences.append(
                [self.word_index[ch] for ch in text if ch in self.word_index]
            )
        return sequences


def pad_sequences(
    sequences: Sequence[Sequence[int]],
    maxlen: int | None = None,
    dtype: str = "int32",
    value: int = 0,
) -> np.ndarray:
    """Match ``tensorflow.keras.preprocessing.sequence.pad_sequences`` (pre-pad)."""
    if maxlen is None:
        maxlen = max((len(seq) for seq in sequences), default=0)
    array = np.full((len(sequences), maxlen), value, dtype=dtype)
    for index, seq in enumerate(sequences):
        if not seq:
            continue
        truncated = list(seq)[-maxlen:]
        array[index, maxlen - len(truncated) :] = truncated
    return array
