from __future__ import annotations

import html
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import combine_review_data, file_status, load_datasets, normalize_date_column
from src.model_evaluation import (
    EXPECTED_MODELS,
    get_best_model,
    get_classification_report,
    get_confusion_matrix,
    get_model_metrics,
)
from src.preprocessing import (
    PREPROCESSING_STEPS,
    preprocessing_statistics,
    top_words_from_series,
    transformation_examples,
)
from src.model_pipeline import normalize_text
from src.utils import create_kpi_card, filter_dataframe, format_number, inject_dashboard_css, safe_options
from src.visualization import (
    count_bar,
    daily_rating_trend,
    daily_review_trend,
    grouped_bar,
    model_metric_chart,
    plot_confusion_matrix,
)
from src.rag import ReviewRetriever, build_rag_from_data


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "models" / "sentiment_pipeline.joblib"
RAG_CACHE_KEY = "rag_retriever"

st.set_page_config(
    page_title="Dashboard Analisis Sentimen Grab",
    page_icon="G",
    layout="wide",
)
inject_dashboard_css()


def show_insight(text: str) -> None:
    st.markdown(f"<div class='insight-box'>{text}</div>", unsafe_allow_html=True)


def dataframe_preview(df: pd.DataFrame, rows: int = 100) -> None:
    st.dataframe(df.head(rows), hide_index=True, use_container_width=True)


def section_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-card-title">{html.escape(title)}</div>
            <div class="section-card-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pipeline_steps() -> None:
    labels = [
        "Raw Review",
        "Cleaning",
        "Case Folding",
        "Normalization",
        "Stopword Removal",
        "Stemming",
        "Word2Vec",
        "Machine Learning",
    ]
    items = []
    for index, label in enumerate(labels, start=1):
        items.append(
            f"""
            <div class="pipeline-step">
                <div class="pipeline-step-number">Step {index}</div>
                <div class="pipeline-step-title">{html.escape(label)}</div>
            </div>
            """
        )
    st.markdown(f"<div class='pipeline-grid'>{''.join(items)}</div>", unsafe_allow_html=True)


def word_frequency_chart(df: pd.DataFrame, title: str) -> None:
    if df.empty or not {"Kata", "Frekuensi"}.issubset(df.columns):
        st.info(f"{title} belum tersedia.")
        return
    fig = px.bar(
        df.sort_values("Frekuensi"),
        x="Frekuensi",
        y="Kata",
        orientation="h",
        text="Frekuensi",
        title=title,
        color_discrete_sequence=["#4dabf7"],
    )
    fig.update_layout(
        template="plotly_dark",
        height=360,
        margin=dict(l=10, r=10, t=55, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Frekuensi",
        yaxis_title="",
    )
    st.plotly_chart(fig, use_container_width=True)


@st.cache_resource(show_spinner=False)
def load_sentiment_model(path: str) -> dict | None:
    model_path = Path(path)
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception:
        return None


datasets = load_datasets(DATA_DIR)
scraper_df = normalize_date_column(datasets["Scraper"])
preprocess_df = datasets["Preprocessing"]
sentiment_df = datasets["Labelling Sentimen"]
aspect_df = datasets["Klasifikasi Aspek"]
word_freq_df = datasets["Frekuensi Kata"]
review_df = normalize_date_column(combine_review_data(scraper_df, preprocess_df))

with st.sidebar:
    st.subheader("Filter Dashboard")

    if "score" in review_df.columns and not review_df.empty:
        score_min = int(pd.to_numeric(review_df["score"], errors="coerce").min())
        score_max = int(pd.to_numeric(review_df["score"], errors="coerce").max())
        rating_range = st.slider("Rating", score_min, score_max, (score_min, score_max))
    else:
        rating_range = None

    if "at" in review_df.columns and review_df["at"].notna().any():
        min_date = review_df["at"].min().date()
        max_date = review_df["at"].max().date()
        selected_dates = st.date_input("Rentang tanggal", (min_date, max_date))
    else:
        selected_dates = None

    sentiment_options = safe_options(sentiment_df, "Sentiment")
    selected_sentiments = st.multiselect("Sentimen", sentiment_options, default=sentiment_options)

    aspect_options = safe_options(aspect_df, "Kategory")
    selected_aspects = st.multiselect("Aspek", aspect_options, default=aspect_options)

    st.divider()
    st.caption("Status file data")
    st.dataframe(file_status(DATA_DIR), hide_index=True, use_container_width=True)

filtered_reviews = filter_dataframe(review_df, rating_range=rating_range)
if (
    selected_dates
    and isinstance(selected_dates, tuple)
    and len(selected_dates) == 2
    and "at" in filtered_reviews.columns
):
    start_date, end_date = selected_dates
    filtered_reviews = filtered_reviews[filtered_reviews["at"].dt.date.between(start_date, end_date)]

filtered_sentiment = filter_dataframe(
    sentiment_df,
    rating_range=rating_range,
    sentiments=selected_sentiments,
)
filtered_aspect = filter_dataframe(
    aspect_df,
    sentiments=selected_sentiments,
    aspects=selected_aspects,
)

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">Grab App Review Sentiment Analysis</div>
        <div class="hero-subtitle">
            Dashboard analisis sentimen ulasan aplikasi Grab menggunakan representasi Word2Vec
            dan perbandingan algoritma klasifikasi untuk portfolio data science.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

total_reviews = len(filtered_reviews) if not filtered_reviews.empty else len(review_df)
avg_rating = pd.to_numeric(filtered_reviews.get("score"), errors="coerce").mean() if "score" in filtered_reviews.columns else None
positive_count = (
    sentiment_df["Sentiment"].astype(str).str.lower().eq("positif").sum()
    if "Sentiment" in sentiment_df.columns
    else 0
)

kpi_cols = st.columns(4)
with kpi_cols[0]:
    create_kpi_card("Total ulasan", format_number(total_reviews), "Setelah filter dashboard")
with kpi_cols[1]:
    create_kpi_card("Rata-rata rating", format_number(avg_rating, 2), "Skala 1 sampai 5")
with kpi_cols[2]:
    create_kpi_card("Data preprocessing", format_number(len(preprocess_df)), "Baris hasil olah teks")
with kpi_cols[3]:
    create_kpi_card("Label positif", format_number(int(positive_count)), "Berdasarkan data labelling")

tabs = st.tabs(
    [
        "Ringkasan",
        "Sentimen",
        "Aspek",
        "Model Performance",
        "Live Prediction",
        "RAG Inference",
        "Preprocessing",
        "Data Explorer",
    ]
)

with tabs[0]:
    left, right = st.columns(2)
    with left:
        if not filtered_reviews.empty and "score" in filtered_reviews.columns:
            st.plotly_chart(count_bar(filtered_reviews, "score", "Distribusi Rating"), use_container_width=True)
        else:
            st.info("Data rating belum tersedia.")
    with right:
        if not filtered_reviews.empty and {"at", "score"}.issubset(filtered_reviews.columns):
            st.plotly_chart(daily_review_trend(filtered_reviews), use_container_width=True)
        else:
            st.info("Data tanggal ulasan belum tersedia.")

    if not filtered_reviews.empty and {"at", "score"}.issubset(filtered_reviews.columns):
        st.plotly_chart(daily_rating_trend(filtered_reviews), use_container_width=True)

    if not filtered_reviews.empty and "score" in filtered_reviews.columns:
        dominant_rating = filtered_reviews["score"].mode().iloc[0]
        show_insight(
            f"Rating yang paling sering muncul adalah {dominant_rating}. "
            f"Rata-rata rating saat ini {format_number(avg_rating, 2)} dari total {format_number(total_reviews)} ulasan."
        )

with tabs[1]:
    left, right = st.columns(2)
    with left:
        if not filtered_sentiment.empty and "Sentiment" in filtered_sentiment.columns:
            st.plotly_chart(count_bar(filtered_sentiment, "Sentiment", "Distribusi Sentimen"), use_container_width=True)
        else:
            st.info("Data sentimen belum tersedia.")
    with right:
        if not filtered_sentiment.empty and {"score", "Sentiment"}.issubset(filtered_sentiment.columns):
            fig = px.histogram(
                filtered_sentiment,
                x="score",
                color="Sentiment",
                barmode="group",
                title="Rating Berdasarkan Sentimen",
                color_discrete_map={"Positif": "#00b894", "Negatif": "#e84d5b", "Netral": "#ffd166"},
            )
            fig.update_layout(template="plotly_dark", height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Data rating berdasarkan sentimen belum tersedia.")

    if not filtered_sentiment.empty and "Sentiment" in filtered_sentiment.columns:
        dominant_sentiment = filtered_sentiment["Sentiment"].mode().iloc[0]
        show_insight(f"Sentimen dominan pada data terfilter adalah {dominant_sentiment}.")
        st.subheader("Contoh Data Sentimen")
        dataframe_preview(filtered_sentiment)

with tabs[2]:
    left, right = st.columns(2)
    with left:
        if not filtered_aspect.empty and "Kategory" in filtered_aspect.columns:
            st.plotly_chart(count_bar(filtered_aspect, "Kategory", "Distribusi Aspek Ulasan"), use_container_width=True)
        else:
            st.info("Data aspek belum tersedia.")
    with right:
        if not filtered_aspect.empty and {"Kategory", "Sentiment"}.issubset(filtered_aspect.columns):
            st.plotly_chart(grouped_bar(filtered_aspect, "Kategory", "Sentiment", "Aspek Berdasarkan Sentimen"), use_container_width=True)
        else:
            st.info("Relasi aspek dan sentimen belum tersedia.")

    if not filtered_aspect.empty and "Kategory" in filtered_aspect.columns:
        dominant_aspect = filtered_aspect["Kategory"].mode().iloc[0]
        show_insight(f"Aspek yang paling banyak dibahas adalah {dominant_aspect}.")
        dataframe_preview(filtered_aspect)

with tabs[3]:
    metrics_df = get_model_metrics(DATA_DIR)
    if metrics_df.empty:
        st.info(
            "Hasil evaluasi model belum tersedia. Simpan file `data/model_metrics.csv` "
            "dengan kolom Model, Accuracy, Precision, Recall, dan F1-Score agar bagian ini aktif."
        )
        st.caption("Model yang disiapkan untuk dibandingkan:")
        st.write(", ".join(EXPECTED_MODELS))
    else:
        best_model = get_best_model(metrics_df)
        dataframe_preview(metrics_df, rows=len(metrics_df))
        st.plotly_chart(model_metric_chart(metrics_df), use_container_width=True)
        if best_model is not None:
            show_insight(
                f"Model terbaik adalah {best_model['Model']} dengan accuracy "
                f"{best_model['Accuracy']:.3f} dan F1-score {best_model['F1-Score']:.3f}."
            )

        matrix_df = get_confusion_matrix(DATA_DIR)
        report_df = get_classification_report(DATA_DIR)
        left, right = st.columns(2)
        with left:
            if not matrix_df.empty:
                st.plotly_chart(plot_confusion_matrix(matrix_df), use_container_width=True)
            else:
                st.info("Confusion matrix model terbaik belum tersedia.")
        with right:
            if not report_df.empty:
                st.subheader("Classification Report")
                dataframe_preview(report_df, rows=len(report_df))
            else:
                st.info("Classification report model terbaik belum tersedia.")

with tabs[4]:
    st.subheader("Sentiment Inference")
    st.caption("Area ini menunjukkan bahwa model tidak hanya dievaluasi, tetapi juga siap digunakan untuk prediksi teks baru.")

    artifact = load_sentiment_model(str(MODEL_PATH))
    if artifact is None:
        st.info("Model belum tersedia. Jalankan `python train.py` untuk membuat `models/sentiment_pipeline.joblib`.")
    else:
        model_name = artifact.get("model_name", "Unknown model")
        model_metrics = artifact.get("metrics", {})
        metric_cols = st.columns(4)
        with metric_cols[0]:
            create_kpi_card("Active model", str(model_name), "Model terbaik dari training pipeline")
        with metric_cols[1]:
            create_kpi_card("Accuracy", format_number(model_metrics.get("Accuracy"), 3), "Data uji")
        with metric_cols[2]:
            create_kpi_card("Precision", format_number(model_metrics.get("Precision"), 3), "Weighted average")
        with metric_cols[3]:
            create_kpi_card("F1-score", format_number(model_metrics.get("F1-Score"), 3), "Weighted average")

        review_text = st.text_area(
            "Masukkan ulasan",
            value="Aplikasi Grab mudah digunakan, driver ramah, dan pesanan cepat sampai.",
            height=120,
        )
        if st.button("Prediksi Sentimen", type="primary"):
            cleaned_text = normalize_text(review_text)
            prediction = artifact["pipeline"].predict([cleaned_text])[0]
            st.success(f"Prediksi sentimen: {prediction}")
            st.caption(f"Teks setelah preprocessing: {cleaned_text or '-'}")

    st.divider()
    st.subheader("API Inference")
    st.code("uvicorn api:app --reload", language="bash")
    st.caption("Endpoint tersedia di `POST /predict` dan `POST /rag` setelah API dijalankan.")

with tabs[5]:
    st.subheader("RAG Inference (Retrieval-Augmented Generation)")
    st.caption("Sistem pencarian ulasan mirip berdasarkan query, dilengkapi distribusi sentimen dari ulasan terkait.")

    @st.cache_resource(show_spinner="Membangun RAG index dari dataset...")
    def load_rag_retriever() -> "ReviewRetriever | None":
        try:
            return build_rag_from_data(DATA_DIR)
        except Exception:
            return None

    rag_retriever = load_rag_retriever()

    if rag_retriever is None or not rag_retriever.is_fitted:
        st.info("RAG index belum tersedia. Pastikan dataset preprocessing ada di folder data/.")
    else:
        rag_cols = st.columns([2, 1])
        with rag_cols[0]:
            rag_query = st.text_input(
                "Masukkan query pencarian",
                value="aplikasi susah login dan driver lambat",
                key="rag_query_input",
            )
        with rag_cols[1]:
            rag_top_k = st.slider("Jumlah hasil retrieval", 3, 20, 5, key="rag_top_k")

        if st.button("Cari Ulasan Mirip", type="primary", key="rag_search_btn"):
            cleaned = normalize_text(rag_query)
            results = rag_retriever.retrieve(cleaned, top_k=rag_top_k)
            dist_info = rag_retriever.get_sentiment_distribution(cleaned, top_k=rag_top_k)

            st.subheader("Ringkasan Retrieval")
            summary_cols = st.columns(4)
            with summary_cols[0]:
                create_kpi_card("Query", rag_query, "Input pengguna")
            with summary_cols[1]:
                create_kpi_card("Cleaned Query", cleaned or "-", "Setelah preprocessing")
            with summary_cols[2]:
                create_kpi_card("Total Ditemukan", str(len(results)), f"Top-{rag_top_k} ulasan")
            with summary_cols[3]:
                create_kpi_card("Model Prediksi", str(
                    artifact["pipeline"].predict([cleaned])[0]
                ) if artifact else "-", "Sentimen dari query")

            if dist_info["distribution"]:
                st.subheader("Distribusi Sentimen Ulasan Terkait")
                dist_df = pd.DataFrame(
                    list(dist_info["distribution"].items()),
                    columns=["Sentimen", "Jumlah"],
                )
                st.plotly_chart(count_bar(dist_df, "Sentimen", "Distribusi Sentimen Retrieval"), use_container_width=True)

            if results:
                st.subheader(f"Top-{len(results)} Ulasan Mirip")
                for i, r in enumerate(results, 1):
                    with st.expander(f"#{i} | Skor: {r['score']:.4f} | Sentimen: {r['label']}"):
                        st.write(r["text"])

            st.divider()
            st.subheader("API RAG Endpoint")
            st.code(
                'curl -X POST http://127.0.0.1:8000/rag \\\n'
                '  -H "Content-Type: application/json" \\\n'
                f'  -d \'{{"query": "{rag_query}", "top_k": {rag_top_k}}}\'',
                language="bash",
            )

with tabs[6]:
    st.subheader("NLP Pipeline Overview")
    st.caption("Alur pengolahan teks dari ulasan mentah sampai siap digunakan oleh Word2Vec dan model klasifikasi.")
    pipeline_steps()

    st.divider()
    st.subheader("Tahapan Preprocessing")
    step_rows = st.columns(4)
    for index, (_, label, description) in enumerate(PREPROCESSING_STEPS):
        with step_rows[index % 4]:
            section_card(label, description)
        if index == 3:
            step_rows = st.columns(4)

    st.divider()
    st.subheader("Preprocessing Statistics")
    stats = preprocessing_statistics(scraper_df, preprocess_df)
    stat_cols = st.columns(4)
    with stat_cols[0]:
        create_kpi_card("Total raw reviews", format_number(stats["raw_total"]), "Data hasil scraping")
    with stat_cols[1]:
        create_kpi_card("Total processed reviews", format_number(stats["processed_total"]), "Data hasil preprocessing")
    with stat_cols[2]:
        success_value = f"{stats['success_rate']:.2f}%" if stats["success_rate"] is not None else "-"
        create_kpi_card("Processing success rate", success_value, "Processed dibanding raw")
    with stat_cols[3]:
        create_kpi_card("Avg length before", format_number(stats["avg_before"], 2), "Karakter per review")

    stat_cols = st.columns(4)
    with stat_cols[0]:
        create_kpi_card("Avg length after", format_number(stats["avg_after"], 2), "Karakter per review")
    with stat_cols[1]:
        create_kpi_card("Vocabulary before", format_number(stats["vocab_before"]), "Token unik sebelum preprocessing")
    with stat_cols[2]:
        create_kpi_card("Vocabulary after", format_number(stats["vocab_after"]), "Token unik setelah preprocessing")
    with stat_cols[3]:
        reduction_value = f"{stats['vocab_reduction']:.2f}%" if stats["vocab_reduction"] is not None else "-"
        create_kpi_card("Vocabulary reduction", reduction_value, "Penurunan token unik")

    st.divider()
    st.subheader("Contoh Transformasi Teks")
    examples = transformation_examples(preprocess_df, limit=3)
    if examples:
        labels = {
            "content": "Original Review",
            "cleaning": "Cleaning",
            "case_folding": "Case Folding",
            "normalisasi": "Normalization",
            "stopword removal": "Stopword Removal",
            "stemming": "Stemming",
        }
        for example_index, example in enumerate(examples, start=1):
            parts = [f"<div class='text-example'><div class='section-card-title'>Contoh {example_index}</div>"]
            for column, label in labels.items():
                if column in example:
                    value = html.escape(example[column])
                    parts.append(
                        f"<div class='text-example-label'>{html.escape(label)}</div>"
                        f"<div class='text-example-value'>{value}</div>"
                    )
            parts.append("</div>")
            st.markdown("".join(parts), unsafe_allow_html=True)
    else:
        st.info("Contoh transformasi teks belum tersedia karena data preprocessing kosong atau kolom tidak ditemukan.")

    st.divider()
    st.subheader("Word Frequency Before vs After")
    top_n = st.slider("Jumlah kata teratas untuk grafik", 10, 50, 15, key="preprocessing_word_top_n")
    before_column = stats["before_column"]
    after_column = stats["after_column"]
    before_freq_df = (
        top_words_from_series(preprocess_df[before_column], top_n)
        if before_column and before_column in preprocess_df.columns
        else pd.DataFrame()
    )
    if not word_freq_df.empty and {"Kata", "Frekuensi"}.issubset(word_freq_df.columns):
        after_freq_df = word_freq_df.sort_values("Frekuensi", ascending=False).head(top_n)
    elif after_column and after_column in preprocess_df.columns:
        after_freq_df = top_words_from_series(preprocess_df[after_column], top_n)
    else:
        after_freq_df = pd.DataFrame()

    freq_cols = st.columns(2)
    with freq_cols[0]:
        if before_freq_df.empty:
            st.info("Data frekuensi sebelum preprocessing belum tersedia.")
        else:
            word_frequency_chart(before_freq_df, "Top Words Before Preprocessing")
    with freq_cols[1]:
        word_frequency_chart(after_freq_df, "Top Words After Preprocessing")

    st.divider()
    st.subheader("Word2Vec Configuration")
    config_cols = st.columns(3)
    config_items = [
        ("Vector Size", "Belum tersedia di dashboard"),
        ("Window", "Belum tersedia di dashboard"),
        ("Min Count", "Belum tersedia di dashboard"),
        ("Workers", "Belum tersedia di dashboard"),
        ("Architecture", "Belum tersedia di dashboard"),
        ("Training Corpus", "Kolom hasil preprocessing"),
    ]
    for index, (label, value) in enumerate(config_items):
        with config_cols[index % 3]:
            section_card(label, value)
        if index == 2:
            config_cols = st.columns(3)

    st.divider()
    st.subheader("Preprocessing Insight")
    insight_lines = []
    if stats["processed_total"]:
        insight_lines.append(f"Total ulasan berhasil diproses sebanyak {format_number(stats['processed_total'])}.")
    if stats["vocab_reduction"] is not None:
        insight_lines.append(f"Setelah preprocessing, vocabulary berkurang sebesar {stats['vocab_reduction']:.2f}%.")
    if not after_freq_df.empty:
        top_word = after_freq_df.sort_values("Frekuensi", ascending=False).iloc[0]
        insight_lines.append(f"Kata paling sering muncul setelah preprocessing adalah '{top_word['Kata']}'.")
    insight_lines.append("Data hasil preprocessing siap digunakan untuk Word2Vec dan model klasifikasi.")
    show_insight("<br>".join(html.escape(line) for line in insight_lines))

with tabs[7]:
    dataset_name = st.selectbox("Pilih dataset", list(datasets.keys()))
    selected_df = datasets[dataset_name].copy()

    search_text = st.text_input("Search text")
    explorer_rating = None
    if "score" in selected_df.columns and not selected_df.empty:
        explorer_min = int(pd.to_numeric(selected_df["score"], errors="coerce").min())
        explorer_max = int(pd.to_numeric(selected_df["score"], errors="coerce").max())
        explorer_rating = st.slider("Filter rating", explorer_min, explorer_max, (explorer_min, explorer_max), key="explorer_rating")

    explorer_sentiments = st.multiselect(
        "Filter sentimen",
        safe_options(selected_df, "Sentiment"),
        default=safe_options(selected_df, "Sentiment"),
        key="explorer_sentiments",
    )
    explorer_aspects = st.multiselect(
        "Filter aspek",
        safe_options(selected_df, "Kategory"),
        default=safe_options(selected_df, "Kategory"),
        key="explorer_aspects",
    )

    display_df = filter_dataframe(
        selected_df,
        search_text=search_text,
        rating_range=explorer_rating,
        sentiments=explorer_sentiments,
        aspects=explorer_aspects,
    )
    st.write(f"Menampilkan preview 100 dari {format_number(len(display_df))} baris hasil filter.")
    dataframe_preview(display_df)
    st.download_button(
        "Download CSV hasil filter",
        display_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{dataset_name.lower().replace(' ', '_')}_filtered.csv",
        mime="text/csv",
    )
