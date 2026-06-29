from __future__ import annotations

import pandas as pd
import streamlit as st


def format_number(value, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "-"
    if isinstance(value, float):
        return f"{value:,.{decimals}f}"
    return f"{value:,}"


def create_kpi_card(label: str, value: str, help_text: str | None = None) -> None:
    subtitle = f"<span>{help_text}</span>" if help_text else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-help">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def filter_dataframe(
    df: pd.DataFrame,
    search_text: str = "",
    rating_range: tuple[int, int] | None = None,
    sentiments: list[str] | None = None,
    aspects: list[str] | None = None,
) -> pd.DataFrame:
    if df.empty:
        return df

    result = df.copy()
    if rating_range and "score" in result.columns:
        result = result[result["score"].between(rating_range[0], rating_range[1])]

    if sentiments and "Sentiment" in result.columns:
        result = result[result["Sentiment"].astype(str).isin(sentiments)]

    if aspects and "Kategory" in result.columns:
        result = result[result["Kategory"].astype(str).isin(aspects)]

    if search_text:
        text_columns = result.select_dtypes(include="object").columns
        mask = pd.Series(False, index=result.index)
        for column in text_columns:
            mask = mask | result[column].astype(str).str.contains(
                search_text, case=False, na=False
            )
        result = result[mask]

    return result


def safe_options(df: pd.DataFrame, column: str) -> list[str]:
    if df.empty or column not in df.columns:
        return []
    return sorted(df[column].dropna().astype(str).unique())


def inject_dashboard_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: #0f1218;
            color: #f6f7fb;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        [data-testid="stSidebar"] {
            background: #151922;
            border-right: 1px solid #252b38;
        }
        h1, h2, h3 {
            letter-spacing: 0;
        }
        div[data-baseweb="tab-list"] {
            gap: .4rem;
        }
        button[data-baseweb="tab"] {
            background: #171c25;
            border-radius: 8px;
            border: 1px solid #252b38;
            color: #d8dce7;
            height: 42px;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            border-color: #e84d5b;
            color: #ffffff;
        }
        .hero {
            border: 1px solid #252b38;
            background: linear-gradient(135deg, #151a23 0%, #10141b 100%);
            border-radius: 8px;
            padding: 1.4rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 750;
            margin-bottom: .35rem;
        }
        .hero-subtitle {
            color: #b9c0cf;
            font-size: 1rem;
            max-width: 900px;
        }
        .kpi-card {
            background: #171c25;
            border: 1px solid #252b38;
            border-radius: 8px;
            padding: 1rem;
            min-height: 116px;
        }
        .kpi-label {
            color: #9da7bb;
            font-size: .86rem;
            margin-bottom: .35rem;
        }
        .kpi-value {
            color: #ffffff;
            font-size: 1.85rem;
            font-weight: 760;
            line-height: 1.2;
        }
        .kpi-help {
            color: #7f8aa0;
            font-size: .8rem;
            margin-top: .35rem;
        }
        .insight-box {
            background: #121721;
            border-left: 3px solid #e84d5b;
            border-radius: 6px;
            padding: .85rem 1rem;
            color: #d8dce7;
            margin: .8rem 0 1rem;
        }
        .section-card {
            background: #171c25;
            border: 1px solid #252b38;
            border-radius: 8px;
            padding: 1rem;
            height: 100%;
        }
        .section-card-title {
            color: #ffffff;
            font-size: .98rem;
            font-weight: 700;
            margin-bottom: .4rem;
        }
        .section-card-body {
            color: #b9c0cf;
            font-size: .88rem;
            line-height: 1.45;
        }
        .pipeline-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: .75rem;
            margin: .75rem 0 1.25rem;
        }
        .pipeline-step {
            background: #171c25;
            border: 1px solid #252b38;
            border-radius: 8px;
            padding: .85rem;
            position: relative;
            min-height: 86px;
        }
        .pipeline-step-number {
            color: #e84d5b;
            font-size: .78rem;
            font-weight: 700;
            margin-bottom: .25rem;
        }
        .pipeline-step-title {
            color: #ffffff;
            font-weight: 700;
            font-size: .95rem;
        }
        .text-example {
            background: #121721;
            border: 1px solid #252b38;
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: .85rem;
        }
        .text-example-label {
            color: #9da7bb;
            font-size: .78rem;
            font-weight: 700;
            text-transform: uppercase;
            margin-top: .65rem;
        }
        .text-example-value {
            color: #f6f7fb;
            font-size: .9rem;
            line-height: 1.45;
            word-break: break-word;
        }
        @media (max-width: 900px) {
            .pipeline-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 560px) {
            .pipeline-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
