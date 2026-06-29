from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from gensim.models import Word2Vec
from sklearn.base import BaseEstimator, TransformerMixin


STOPWORDS = {
    "ada",
    "agar",
    "akan",
    "aku",
    "anda",
    "atau",
    "bagaimana",
    "bagi",
    "bahwa",
    "bisa",
    "dan",
    "dari",
    "dengan",
    "di",
    "dia",
    "ini",
    "itu",
    "jadi",
    "jika",
    "juga",
    "karena",
    "ke",
    "kita",
    "lagi",
    "lebih",
    "maka",
    "mereka",
    "nya",
    "oleh",
    "pada",
    "saat",
    "saya",
    "sebagai",
    "seperti",
    "sudah",
    "supaya",
    "tapi",
    "telah",
    "untuk",
    "yang",
}


def normalize_text(text: object) -> str:
    value = "" if text is None else str(text)
    value = value.lower()
    value = re.sub(r"http\S+|www\.\S+", " ", value)
    value = re.sub(r"[^a-zA-Z\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    tokens = [token for token in value.split() if token not in STOPWORDS and len(token) > 1]
    return " ".join(tokens)


def tokenize_documents(documents: Iterable[object]) -> list[list[str]]:
    return [normalize_text(document).split() for document in documents]


class Word2VecVectorizer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 1,
        sg: int = 1,
        workers: int = 1,
        epochs: int = 20,
        seed: int = 42,
    ) -> None:
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg
        self.workers = workers
        self.epochs = epochs
        self.seed = seed

    def fit(self, X: Iterable[object], y: object = None) -> "Word2VecVectorizer":
        tokenized = tokenize_documents(X)
        self.model_ = Word2Vec(
            sentences=tokenized,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            workers=self.workers,
            epochs=self.epochs,
            seed=self.seed,
        )
        return self

    def transform(self, X: Iterable[object]) -> np.ndarray:
        tokenized = tokenize_documents(X)
        vectors = []
        for tokens in tokenized:
            token_vectors = [
                self.model_.wv[token]
                for token in tokens
                if token in self.model_.wv
            ]
            if token_vectors:
                vectors.append(np.mean(token_vectors, axis=0))
            else:
                vectors.append(np.zeros(self.vector_size, dtype=np.float32))
        return np.vstack(vectors)
