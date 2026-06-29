from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


COLOR_SEQUENCE = ["#00b894", "#4dabf7", "#ffd166", "#e84d5b", "#b197fc", "#63e6be"]
SENTIMENT_COLORS = {
    "Positif": "#00b894",
    "Negatif": "#e84d5b",
    "Netral": "#ffd166",
}


def apply_chart_layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=55, b=20),
        legend_title_text="",
        font=dict(color="#f6f7fb"),
    )
    return fig


def count_bar(df: pd.DataFrame, column: str, title: str, height: int = 340) -> go.Figure:
    counts = df[column].value_counts().reset_index()
    counts.columns = [column, "Jumlah"]
    fig = px.bar(
        counts,
        x=column,
        y="Jumlah",
        text="Jumlah",
        color=column,
        color_discrete_map=SENTIMENT_COLORS,
        color_discrete_sequence=COLOR_SEQUENCE,
        title=title,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Jumlah")
    return apply_chart_layout(fig, height)


def daily_review_trend(df: pd.DataFrame) -> go.Figure:
    trend = (
        df.dropna(subset=["at"])
        .assign(tanggal=lambda frame: frame["at"].dt.date)
        .groupby("tanggal", as_index=False)
        .agg(jumlah=("score", "count"))
    )
    fig = px.line(trend, x="tanggal", y="jumlah", markers=True, title="Tren Jumlah Ulasan per Hari")
    fig.update_layout(xaxis_title="", yaxis_title="Jumlah ulasan")
    return apply_chart_layout(fig)


def daily_rating_trend(df: pd.DataFrame) -> go.Figure:
    trend = (
        df.dropna(subset=["at"])
        .assign(tanggal=lambda frame: frame["at"].dt.date)
        .groupby("tanggal", as_index=False)
        .agg(rating=("score", "mean"))
    )
    fig = px.line(trend, x="tanggal", y="rating", markers=True, title="Tren Rata-rata Rating per Hari")
    fig.update_layout(xaxis_title="", yaxis_title="Rating rata-rata", yaxis_range=[0, 5])
    return apply_chart_layout(fig)


def grouped_bar(df: pd.DataFrame, x: str, color: str, title: str, height: int = 360) -> go.Figure:
    grouped = df.groupby([x, color], as_index=False).size().rename(columns={"size": "Jumlah"})
    fig = px.bar(
        grouped,
        x=x,
        y="Jumlah",
        color=color,
        barmode="group",
        title=title,
        color_discrete_map=SENTIMENT_COLORS,
        color_discrete_sequence=COLOR_SEQUENCE,
    )
    fig.update_layout(xaxis_title="", yaxis_title="Jumlah")
    return apply_chart_layout(fig, height)


def word_frequency_bar(df: pd.DataFrame, top_n: int) -> go.Figure:
    top_words = df.sort_values("Frekuensi", ascending=False).head(top_n)
    fig = px.bar(
        top_words.sort_values("Frekuensi"),
        x="Frekuensi",
        y="Kata",
        orientation="h",
        text="Frekuensi",
        title=f"Top {top_n} Frekuensi Kata",
        color_discrete_sequence=["#4dabf7"],
    )
    fig.update_layout(xaxis_title="Frekuensi", yaxis_title="")
    return apply_chart_layout(fig, min(520, 260 + top_n * 18))


def model_metric_chart(metrics_df: pd.DataFrame) -> go.Figure:
    melted = metrics_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
        var_name="Metrik",
        value_name="Nilai",
    )
    fig = px.bar(
        melted,
        x="Model",
        y="Nilai",
        color="Metrik",
        barmode="group",
        title="Perbandingan Performa Model",
        color_discrete_sequence=COLOR_SEQUENCE,
    )
    fig.update_layout(xaxis_title="", yaxis_title="Skor", yaxis_range=[0, 1])
    return apply_chart_layout(fig, 430)


def plot_confusion_matrix(matrix: pd.DataFrame, title: str = "Confusion Matrix") -> go.Figure:
    fig = px.imshow(
        matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale=["#141a24", "#4dabf7", "#e84d5b"],
        title=title,
    )
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
    return apply_chart_layout(fig, 380)

