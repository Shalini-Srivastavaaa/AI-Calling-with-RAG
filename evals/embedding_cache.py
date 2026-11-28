"""On-disk embedding cache: re-running or extending an eval only pays for texts it has not seen before."""
import hashlib
import os

import numpy as np


class CachedEmbedder:
    def __init__(self, embed_fn, path=None, tag=""):
        self.embed_fn, self.path, self.tag = embed_fn, path, tag
        self.cache, self.hits, self.misses = {}, 0, 0
        if path and os.path.exists(path):
            with np.load(path) as stored:
                self.cache = {k: stored[k] for k in stored.files}

    def _key(self, text, task_type):
        return hashlib.sha1(f"{self.tag}|{task_type}|{text}".encode("utf-8")).hexdigest()

    def __call__(self, texts, task_type):
        keys = [self._key(t, task_type) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self.cache]
        if missing:
            fresh = self.embed_fn([texts[i] for i in missing], task_type)
            for i, vec in zip(missing, fresh):
                self.cache[keys[i]] = np.asarray(vec, dtype=np.float32)
        self.misses += len(missing)
        self.hits += len(texts) - len(missing)
        return np.stack([self.cache[k] for k in keys])

    def save(self):
        if self.path and self.cache:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            np.savez_compressed(self.path, **self.cache)
