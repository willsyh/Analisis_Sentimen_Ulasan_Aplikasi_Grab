from __future__ import annotations

from collections import Counter

import pandas as pd


PREPROCESSING_STEPS = [
    ("content", "Raw Review", "Data ulasan asli hasil scraping dari aplikasi Grab."),
    ("cleaning", "Cleaning", "Menghapus karakter yang tidak relevan dan merapikan teks."),
    ("case_folding", "Case Folding", "Mengubah seluruh teks menjadi huruf kecil."),
    ("normalisasi", "Normalization", "Mengubah kata tidak baku menjadi kata baku."),
    ("stopword removal", "Stopword Removal", "Menghapus kata umum yang kurang bermakna dalam analisis sentimen."),
    ("stemming", "Stemming", "Mengubah kata berimbuhan menjadi bentuk dasar jika tersedia."),
    ("word2vec", "Word2Vec", "Mengubah teks hasil preprocessing menjadi vektor numerik."),
    (
        "machine_learning",
        "Machine Learning",
        "Vektor digunakan untuk melatih dan membandingkan model Logistic Regression, SVM, KNN, Naive Bayes, Random Forest, Decision Tree, dan Neural Network.",
    ),
]


def preprocessing_columns(df: pd.DataFrame) -> list[str]:
    return [column for column, _, _ in PREPROCESSING_STEPS if column in df.columns]


def text_column(df: pd.DataFrame, preferred: list[str]) -> str | None:
    for column in preferred:
        if column in df.columns:
            return column
    return None


def vocabulary(series: pd.Series) -> set[str]:
    words: set[str] = set()
    for text in series.dropna().astype(str):
        words.update(token for token in text.lower().split() if token.strip())
    return words


def top_words_from_series(series: pd.Series, top_n: int) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    for text in series.dropna().astype(str):
        counter.update(token.strip().lower() for token in text.split() if token.strip())
    return pd.DataFrame(counter.most_common(top_n), columns=["Kata", "Frekuensi"])


def preprocessing_statistics(raw_df: pd.DataFrame, preprocess_df: pd.DataFrame) -> dict[str, object]:
    before_column = text_column(preprocess_df, ["content", "review", "text"])
    after_column = text_column(preprocess_df, ["stemming", "stopword removal", "normalisasi", "case_folding", "cleaning"])

    raw_total = len(raw_df) if not raw_df.empty else len(preprocess_df)
    processed_total = len(preprocess_df)
    success_rate = (processed_total / raw_total * 100) if raw_total else None

    before_lengths = preprocess_df[before_column].dropna().astype(str).str.len() if before_column else pd.Series(dtype=float)
    after_lengths = preprocess_df[after_column].dropna().astype(str).str.len() if after_column else pd.Series(dtype=float)

    before_vocab = vocabulary(preprocess_df[before_column]) if before_column else set()
    after_vocab = vocabulary(preprocess_df[after_column]) if after_column else set()
    reduction = ((len(before_vocab) - len(after_vocab)) / len(before_vocab) * 100) if before_vocab else None

    return {
        "raw_total": raw_total,
        "processed_total": processed_total,
        "success_rate": success_rate,
        "avg_before": before_lengths.mean() if not before_lengths.empty else None,
        "avg_after": after_lengths.mean() if not after_lengths.empty else None,
        "vocab_before": len(before_vocab) if before_vocab else None,
        "vocab_after": len(after_vocab) if after_vocab else None,
        "vocab_reduction": reduction,
        "before_column": before_column,
        "after_column": after_column,
    }


def transformation_examples(preprocess_df: pd.DataFrame, limit: int = 3) -> list[dict[str, str]]:
    columns = ["content", "cleaning", "case_folding", "normalisasi", "stopword removal", "stemming"]
    available = [column for column in columns if column in preprocess_df.columns]
    if preprocess_df.empty or not available:
        return []

    examples = []
    for _, row in preprocess_df[available].dropna(how="all").head(limit).iterrows():
        examples.append({column: str(row.get(column, "-")) for column in available})
    return examples
