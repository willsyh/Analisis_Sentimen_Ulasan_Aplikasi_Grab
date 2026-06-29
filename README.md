# Grab App Review Sentiment AI System

Proyek ini membangun sistem analisis sentimen ulasan aplikasi Grab berbasis NLP. Sistem mencakup eksplorasi data, preprocessing teks, representasi Word2Vec, perbandingan beberapa algoritma machine learning (termasuk PyTorch), RAG untuk pencarian ulasan cerdas, penyimpanan model terbaik, dashboard interaktif, dan REST API untuk inference.

## AI Engineering Highlights

- End-to-end NLP pipeline dari data ulasan sampai model siap pakai.
- Representasi teks menggunakan Word2Vec average embedding.
- Perbandingan model Logistic Regression, SVM, KNN, Naive Bayes, Random Forest, Decision Tree, Neural Network (scikit-learn), dan **PyTorch Deep Learning**.
- **RAG (Retrieval-Augmented Generation)** untuk pencarian ulasan mirip berdasarkan query dengan distribusi sentimen.
- Model terbaik disimpan sebagai artefak `models/sentiment_pipeline.joblib`.
- File evaluasi otomatis dibuat untuk dashboard: metrik model, confusion matrix, dan classification report.
- Dashboard Streamlit memiliki tab live prediction dan **RAG Inference** untuk mencoba model.
- FastAPI menyediakan endpoint inference `POST /predict` dan `POST /rag`.

## Tech Stack

Python, **PyTorch**, Streamlit, Pandas, Scikit-learn, Gensim Word2Vec, FastAPI, Plotly, Matplotlib, Joblib.

## Project Structure

```text
.
├── app.py
├── api.py
├── train.py
├── requirements.txt
├── data/
│   ├── Hasil_Labelling_Data_Rating.csv
│   ├── Hasil_Preprocessing_Data.csv
│   ├── Hasil_Aspek_Klasifikasi.csv
│   ├── frekuensi_kata_awal.csv
│   ├── hasil_scraper_ulasan_app_grab.csv
│   ├── model_metrics.csv
│   ├── confusion_matrix_best_model.csv
│   └── classification_report_best_model.csv
├── models/
│   └── sentiment_pipeline.joblib
├── notebooks/
└── src/
    ├── data_loader.py
    ├── model_evaluation.py
    ├── model_pipeline.py
    ├── preprocessing.py
    ├── pytorch_model.py
    ├── rag.py
    ├── utils.py
    └── visualization.py
```

## Dataset

Dataset berisi ulasan aplikasi Grab dan hasil pengolahan:

- `hasil_scraper_ulasan_app_grab.csv`: data ulasan hasil scraping.
- `Hasil_Preprocessing_Data.csv`: data hasil preprocessing teks.
- `Hasil_Labelling_Data_Rating.csv`: data teks dan label sentimen.
- `Hasil_Aspek_Klasifikasi.csv`: data klasifikasi aspek ulasan.
- `frekuensi_kata_awal.csv`: frekuensi kata hasil preprocessing.

## Model Training

Install dependency:

```bash
pip install -r requirements.txt
```

Jalankan training:

```bash
python train.py
```

Output training:

- `models/sentiment_pipeline.joblib`
- `data/model_metrics.csv`
- `data/confusion_matrix_best_model.csv`
- `data/classification_report_best_model.csv`

Hasil training terakhir:

| Model | Accuracy | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: | ---: |
| Neural Network | 0.8847 | 0.8892 | 0.8847 | 0.8843 |
| Random Forest | 0.8809 | 0.8840 | 0.8809 | 0.8807 |
| Support Vector Machine | 0.8809 | 0.8846 | 0.8809 | 0.8807 |
| Logistic Regression | 0.8805 | 0.8835 | 0.8805 | 0.8803 |
| K-Nearest Neighbor | 0.8730 | 0.8774 | 0.8730 | 0.8727 |
| Naive Bayes | 0.8381 | 0.8455 | 0.8381 | 0.8373 |
| Decision Tree | 0.8228 | 0.8230 | 0.8228 | 0.8228 |

## Run Dashboard

```bash
streamlit run app.py
```

Dashboard menyediakan:

- Ringkasan rating dan tren ulasan.
- Distribusi sentimen.
- Analisis aspek.
- Perbandingan performa model (termasuk PyTorch).
- Live prediction dari model terbaik.
- **RAG Inference** untuk pencarian ulasan mirip.
- Eksplorasi data dan download hasil filter.

## Run API

```bash
uvicorn api:app --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Prediksi sentimen:

```bash
curl -X POST http://127.0.0.1:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"Aplikasi Grab mudah digunakan dan driver ramah.\"}"
```

Contoh response:

```json
{
  "sentiment": "Positif",
  "model_name": "Neural Network",
  "cleaned_text": "aplikasi grab mudah digunakan driver ramah"
}
```

RAG pencarian ulasan mirip:

```bash
curl -X POST http://127.0.0.1:8000/rag ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"aplikasi susah login\", \"top_k\":5}"
```

Contoh response RAG:

```json
{
  "query": "aplikasi susah login",
  "cleaned_query": "aplikasi susah login",
  "total_retrieved": 5,
  "sentiment_distribution": {"Negatif": 3, "Positif": 2},
  "retrieved_reviews": [...],
  "model_prediction": "Negatif"
}
```

## Portfolio Positioning

Proyek ini dapat diposisikan sebagai proyek AI Engineer karena tidak berhenti pada notebook, tetapi sudah memiliki pipeline training (termasuk PyTorch), RAG untuk retrieval cerdas, model artifact, evaluasi terstruktur, dashboard inference, dan API deployment layer.
