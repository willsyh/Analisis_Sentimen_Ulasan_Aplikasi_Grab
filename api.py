from __future__ import annotations

from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.model_pipeline import normalize_text
from src.rag import ReviewRetriever, build_rag_from_data


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_pipeline.joblib"
DATA_DIR = BASE_DIR / "data"

app = FastAPI(
    title="Grab Review Sentiment API",
    description="Inference API untuk prediksi sentimen ulasan aplikasi Grab dengan RAG.",
    version="2.0.0",
)

retriever: ReviewRetriever | None = None


@app.on_event("startup")
def load_retriever() -> None:
    global retriever
    try:
        retriever = build_rag_from_data(DATA_DIR)
    except Exception:
        retriever = None


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=2, examples=["Aplikasi Grab mudah digunakan dan driver ramah."])


class PredictionResponse(BaseModel):
    sentiment: str
    model_name: str
    cleaned_text: str


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=2, examples=["aplikasi grab susah login"])
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedReview(BaseModel):
    text: str
    label: str
    score: float


class RAGResponse(BaseModel):
    query: str
    cleaned_query: str
    total_retrieved: int
    sentiment_distribution: dict[str, int]
    retrieved_reviews: list[RetrievedReview]
    model_prediction: str


def load_model() -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model belum tersedia. Jalankan `python train.py` terlebih dahulu.",
        )
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    artifact = load_model()
    pipeline = artifact["pipeline"]
    cleaned_text = normalize_text(payload.text)
    prediction = pipeline.predict([cleaned_text])[0]
    return PredictionResponse(
        sentiment=str(prediction),
        model_name=str(artifact["model_name"]),
        cleaned_text=cleaned_text,
    )


@app.post("/rag", response_model=RAGResponse)
def rag_predict(payload: RAGRequest) -> RAGResponse:
    if retriever is None or not retriever.is_fitted:
        raise HTTPException(
            status_code=503,
            detail="RAG index belum tersedia. Pastikan dataset ada di folder data/.",
        )

    cleaned_query = normalize_text(payload.query)
    dist_info = retriever.get_sentiment_distribution(cleaned_query, top_k=payload.top_k)

    artifact = load_model()
    pipeline = artifact["pipeline"]
    prediction = str(pipeline.predict([cleaned_query])[0])

    return RAGResponse(
        query=payload.query,
        cleaned_query=cleaned_query,
        total_retrieved=dist_info["total"],
        sentiment_distribution=dist_info["distribution"],
        retrieved_reviews=[
            RetrievedReview(text=r["text"], label=r["label"], score=r["score"])
            for r in dist_info["reviews"]
        ],
        model_prediction=prediction,
    )
