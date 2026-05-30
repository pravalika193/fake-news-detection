# TruthLens AI — Fake News Detection System

A complete, production-ready Machine Learning web application that detects whether a news article is REAL or FAKE using NLP and four trained classifiers.

## Features

- **Real-Time Detection** — Paste any article/headline and get an instant verdict
- **URL Analyzer** — Fetch and analyze news from a URL directly
- **Model Dashboard** — Compare Logistic Regression, Naive Bayes, Random Forest, SVM
- **Analytics** — Dataset distribution, TF-IDF word features, performance charts
- **Prediction History** — SQLite-backed searchable history with delete support
- **Dark Theme** — Professional editorial UI, fully responsive

## Tech Stack

| Layer      | Technologies                                          |
|------------|-------------------------------------------------------|
| Backend    | Python 3.10+, Flask 3.0, Scikit-learn, NLTK, Pandas  |
| Frontend   | HTML5, CSS3, Bootstrap 5, Vanilla JS, Canvas API     |
| Database   | SQLite (via Python `sqlite3`)                        |
| ML/NLP     | TF-IDF Vectorization, Logistic Regression, Naive Bayes, Random Forest, LinearSVC |

---

## Quick Start

### 1. Clone / Download

```bash
git clone <repo-url>
cd fake-news-detection
```

### 2. Create Virtual Environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate Dataset

```bash
cd dataset
python3 generate_dataset.py
cd ..
```

### 5. Train Models

```bash
python3 train_model.py
```

This trains all four classifiers and saves:
- `models/fake_news_model.pkl` — Best model (Logistic Regression)
- `models/tfidf_vectorizer.pkl` — Fitted TF-IDF vectorizer
- `models/model_metrics.json` — All model metrics
- `models/dataset_stats.json` — Dataset statistics
- `models/top_words.json` — Top TF-IDF features

### 6. Run the Application

```bash
python3 app.py
```

Open your browser at: **http://localhost:5000**

---

## Project Structure

```
fake-news-detection/
├── app.py                  # Flask application + API routes
├── train_model.py          # ML training pipeline
├── requirements.txt
├── README.md
│
├── models/
│   ├── fake_news_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── model_metrics.json
│   ├── dataset_stats.json
│   └── top_words.json
│
├── static/
│   ├── css/style.css       # Full custom stylesheet
│   └── js/
│       ├── main.js         # Shared utilities
│       ├── predict.js      # Detection page
│       ├── dashboard.js    # Model charts
│       └── history.js      # History table
│
├── templates/
│   ├── base.html           # Base layout
│   ├── index.html          # Landing page
│   ├── predict.html        # Detection page
│   ├── dashboard.html      # Model comparison
│   ├── analytics.html      # Analytics
│   └── history.html        # Prediction history
│
├── dataset/
│   ├── generate_dataset.py
│   └── news_dataset.csv
│
└── database/
    └── predictions.db      # Auto-created on first run
```

---

## ML Pipeline

```
Raw Text
  ↓ Lowercase + clean URLs/HTML
  ↓ Remove punctuation & special chars
  ↓ Tokenize (NLTK word_tokenize)
  ↓ Remove stopwords
  ↓ Lemmatize (WordNetLemmatizer)
  ↓ TF-IDF Vectorization (10k features, bigrams)
  ↓ Train: LogReg / NB / RF / SVM
  ↓ Evaluate → save best model
  ↓ Prediction + confidence score
```

## API Endpoints

| Method | Endpoint              | Description                      |
|--------|-----------------------|----------------------------------|
| POST   | `/api/predict`        | Predict text → {prediction, confidence, probabilities} |
| POST   | `/api/predict-url`    | Fetch URL and predict            |
| GET    | `/api/history`        | Get prediction history           |
| GET    | `/api/history/stats`  | History statistics               |
| DELETE | `/api/history/delete/<id>` | Delete a prediction entry  |
| GET    | `/api/metrics`        | Model performance metrics        |
| GET    | `/api/stats`          | Dataset statistics               |
| GET    | `/api/top-words`      | Top TF-IDF features              |

---

## Dataset Format

The dataset CSV must have these columns:

```csv
title,text,label
"Fed raises rates","The Federal Reserve announced...",REAL
"BOMBSHELL exposed","SHOCKING truth about...",FAKE
```

Labels: `REAL` or `FAKE` (case-insensitive, normalized automatically).

---

## Running with Production Server

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

---

## Notes

- The synthetic dataset gives 100% accuracy because it was generated with very distinct linguistic patterns. For real-world use, replace with the [Kaggle Fake News dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).
- The URL analyzer requires internet access and may not work on all websites (paywalls, JS-heavy pages).
- NLTK punkt tokenizer is downloaded automatically on first run.

---

*Final Year Project — Machine Learning & NLP*
