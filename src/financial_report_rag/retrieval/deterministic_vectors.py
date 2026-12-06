"""Deterministic lexical vectors for offline KB validation."""
from hashlib import blake2b
import re

import numpy as np


MODEL = "lexical-hash-v1"
DIMENSION = 128


class DeterministicVectors:
    def __init__(self, dimension=DIMENSION):
        self.dimension = dimension
        self.requests = []

    def encode_passages(self, texts):
        vectors = []
        for text in texts:
            vector = np.zeros(self.dimension, dtype=np.float32)
            terms = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.lower())
            for term in terms or [" "]:
                digest = blake2b(term.encode(), digest_size=8).digest()
                vector[int.from_bytes(digest, "little") % self.dimension] += 1
            vectors.append(vector / np.linalg.norm(vector))
        return np.asarray(vectors, dtype=np.float32)

    encode_queries = encode_passages
