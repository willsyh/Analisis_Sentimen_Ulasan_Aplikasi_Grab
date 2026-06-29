from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st


DATA_FILES = {
    "Scraper": "hasil_scraper_ulasan_app_grab.csv",
    "Preprocessing": "Hasil_Preprocessing_Data.csv",
    "Labelling Sentimen": "Hasil_Labelling_Data_Rating.csv",
    "Klasifikasi Aspek": "Hasil_Aspek_Klasifikasi.csv",
    "Frekuensi Kata": "frekuensi_kata_awal.csv",
}


def _readable_path(path: Path) -> str:
    absolute = str(path.resolve())
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        return "\\\\?\\" + absolute
    return absolute


def _path_exists(path: Path) -> bool:
    return path.exists() or os.path.exists(_readable_path(path))


@st.cache_data(show_spinner=False)
def load_csv_data(path: str) -> pd.DataFrame:
    file_path = Path(path)
    if not _path_exists(file_path):
        return pd.DataFrame()
    try:
        return pd.read_csv(_readable_path(file_path))
    except Exception:
        return pd.DataFrame()


def load_datasets(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        name: load_csv_data(str(data_dir / filename))
        for name, filename in DATA_FILES.items()
    }


def file_status(data_dir: Path) -> pd.DataFrame:
    rows = []
    for name, filename in DATA_FILES.items():
        path = data_dir / filename
        exists = _path_exists(path)
        rows.append(
            {
                "Dataset": name,
                "File": filename,
                "Status": "Ada" if exists else "Tidak ada",
                "Ukuran": f"{os.path.getsize(_readable_path(path)) / 1024:,.1f} KB" if exists else "-",
            }
        )
    return pd.DataFrame(rows)


def normalize_date_column(df: pd.DataFrame, column: str = "at") -> pd.DataFrame:
    if df.empty or column not in df.columns:
        return df
    result = df.copy()
    result[column] = pd.to_datetime(result[column], errors="coerce")
    return result


def combine_review_data(scraper_df: pd.DataFrame, preprocess_df: pd.DataFrame) -> pd.DataFrame:
    if not scraper_df.empty:
        return scraper_df
    return preprocess_df.copy()
