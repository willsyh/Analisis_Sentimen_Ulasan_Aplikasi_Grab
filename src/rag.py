from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

from src.model_pipeline import normalize_text, tokenize_documents


class ReviewRetriever:
    def __init__(self, vector_size: int = 100, window: int = 5, min_count: int = 1) -> None:
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.w2v_model: Word2Vec | None = None
        self.review_texts: list[str] = []
        self.review_labels: list[str] = []
        self.review_vectors: np.ndarray | None = None
        self.is_fitted = False

    def _document_vector(self, tokens: list[str]) -> np.ndarray:
        vectors = [
            self.w2v_model.wv[t]
            for t in tokens
            if t in self.w2v_model.wv
        ]
        if vectors:
            return np.mean(vectors, axis=0)
        return np.zeros(self.vector_size, dtype=np.float32)

    def fit(self, texts: list[str], labels: list[str] | None = None) -> "ReviewRetriever":
        self.review_texts = list(texts)
        self.review_labels = list(labels) if labels is not None else [""] * len(texts)

        tokenized = tokenize_documents(texts)
        self.w2v_model = Word2Vec(
            sentences=tokenized,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=1,
            workers=1,
            epochs=20,
            seed=42,
        )

        self.review_vectors = np.vstack([
            self._document_vector(tokens) for tokens in tokenized
        ])
        self.is_fitted = True
        return self

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, object]]:
        if not self.is_fitted:
            return []

        query_tokens = normalize_text(query).split()
        query_vec = self._document_vector(query_tokens)

        norms = np.linalg.norm(self.review_vectors, axis=1)
        norms[norms == 0] = 1e-10
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            query_norm = 1e-10

        similarities = np.dot(self.review_vectors, query_vec) / (norms * query_norm)
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "text": self.review_texts[idx],
                "label": self.review_labels[idx],
                "score": float(similarities[idx]),
            })
        return results

    def get_sentiment_distribution(self, query: str, top_k: int = 10) -> dict[str, object]:
        results = self.retrieve(query, top_k)
        if not results:
            return {"query": query, "total": 0, "distribution": {}, "reviews": []}

        dist: dict[str, int] = {}
        for r in results:
            label = r["label"] if r["label"] else "Unknown"
            dist[label] = dist.get(label, 0) + 1

        return {
            "query": query,
            "total": len(results),
            "distribution": dist,
            "reviews": results,
        }


def build_rag_from_data(data_dir: Path) -> ReviewRetriever:
    retriever = ReviewRetriever()

    text_column = "stopword removal"
    label_column = "Sentiment"

    candidates = [
        data_dir / "Hasil_Labelling_Data_Rating.csv",
        data_dir / "Hasil_Preprocessing_Data.csv",
    ]

    df = pd.DataFrame()
    for path in candidates:
        if path.exists():
            try:
                df = pd.read_csv(str(path))
                if text_column in df.columns:
                    break
            except Exception:
                continue

    if df.empty or text_column not in df.columns:
        return retriever

    valid = df[[text_column]].dropna()
    if label_column in df.columns:
        valid_labels = df.loc[valid.index, label_column].fillna("Unknown").astype(str).tolist()
    else:
        valid_labels = [""] * len(valid)

    texts = valid[text_column].astype(str).tolist()
    retriever.fit(texts, valid_labels)
    return retriever
