"""Deterministic bag-of-words 'embedding' for offline smoke tests. NOT a real model: never publish its numbers."""
import zlib

import numpy as np

from rag.hybrid import tokenize

DIM = 256


def fake_embed(texts, task_type):
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in tokenize(text):
            out[row, zlib.crc32(word.encode("utf-8")) % DIM] += 1
    return out
