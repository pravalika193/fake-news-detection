"""
app.py – Fake News Detection System
Flask backend with prediction, history, analytics, and URL analysis.
"""

import os
import re
import json
import pickle
import sqlite3
import warnings
from datetime import datetime
from functools import lru_cache

import nltk
import numpy as np
from flask import Flask, render_template, request, jsonify

warnings.filterwarnings("ignore")

# ── NLTK ──────────────────────────────────────────────────────────────────────
for resource in ["stopwords", "wordnet", "punkt", "omw-1.4"]:
    nltk.download(resource, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH  = os.path.join(BASE_DIR, "database", "predictions.db")

# ── Database ──────────────────────────────────────────────────────────────────

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                input_text  TEXT    NOT NULL,
                prediction  TEXT    NOT NULL,
                confidence  REAL    NOT NULL,
                source      TEXT    DEFAULT 'manual',
                created_at  TEXT    NOT NULL
            )
        """)
        conn.commit()


def save_prediction(text, prediction, confidence, source="manual"):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO predictions (input_text, prediction, confidence, source, created_at) VALUES (?,?,?,?,?)",
            (text[:500], prediction, confidence, source, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        )
        conn.commit()


def get_predictions(limit=100, search=""):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        if search:
            rows = conn.execute(
                "SELECT * FROM predictions WHERE input_text LIKE ? ORDER BY id DESC LIMIT ?",
                (f"%{search}%", limit)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
    return [dict(r) for r in rows]


# ── ML Helpers ────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_model():
    model_path = os.path.join(BASE_DIR, "models", "fake_news_model.pkl")
    vec_path   = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vec_path, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens
              if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)


def predict_text(text: str):
    """Return prediction dict with label, confidence, probabilities."""
    model, vectorizer = load_model()
    clean = preprocess_text(text)
    vec   = vectorizer.transform([clean])

    # LinearSVC has no predict_proba; use decision_function instead
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        fake_prob = float(proba[1])
        real_prob = float(proba[0])
    else:
        score = model.decision_function(vec)[0]
        # Map decision score → [0,1] via sigmoid
        fake_prob = float(1 / (1 + np.exp(-score)))
        real_prob = 1 - fake_prob

    pred_label = "FAKE" if fake_prob >= 0.5 else "REAL"
    confidence = fake_prob if pred_label == "FAKE" else real_prob

    return {
        "prediction": pred_label,
        "confidence": round(confidence * 100, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "real_probability": round(real_prob * 100, 2),
    }


# ── JSON loaders ──────────────────────────────────────────────────────────────

def load_json(filename):
    path = os.path.join(BASE_DIR, "models", filename)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    stats = load_json("dataset_stats.json") or {}
    metrics = load_json("model_metrics.json") or []
    best_acc = max((m["accuracy"] for m in metrics), default=0)
    return render_template("index.html", stats=stats, best_acc=best_acc)


@app.route("/predict")
def predict_page():
    return render_template("predict.html")


@app.route("/dashboard")
def dashboard():
    metrics = load_json("model_metrics.json") or []
    return render_template("dashboard.html", metrics=metrics)


@app.route("/analytics")
def analytics():
    stats    = load_json("dataset_stats.json") or {}
    top_words = load_json("top_words.json") or []
    metrics  = load_json("model_metrics.json") or []
    return render_template("analytics.html", stats=stats,
                           top_words=top_words, metrics=metrics)


@app.route("/history")
def history():
    return render_template("history.html")


# ── API Endpoints ─────────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text or len(text) < 10:
        return jsonify({"error": "Please enter at least 10 characters."}), 400
    try:
        result = predict_text(text)
        save_prediction(text, result["prediction"], result["confidence"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict-url", methods=["POST"])
def api_predict_url():
    data = request.get_json(force=True)
    url  = (data.get("url") or "").strip()
    if not url:
        return jsonify({"error": "URL is required."}), 400
    try:
        import requests as req
        from bs4 import BeautifulSoup
        resp = req.get(url, timeout=10,
                       headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "lxml")
        # Remove scripts/styles
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        paragraphs = soup.find_all("p")
        text = " ".join(p.get_text(" ", strip=True) for p in paragraphs)
        if len(text) < 50:
            text = soup.get_text(" ", strip=True)[:3000]
        if len(text) < 20:
            return jsonify({"error": "Could not extract meaningful text from URL."}), 400
        result = predict_text(text[:3000])
        result["extracted_text"] = text[:500] + ("…" if len(text) > 500 else "")
        save_prediction(text[:500], result["prediction"], result["confidence"], source="url")
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Failed to fetch URL: {str(e)}"}), 500


@app.route("/api/history")
def api_history():
    search = request.args.get("search", "")
    rows   = get_predictions(100, search)
    return jsonify(rows)


@app.route("/api/history/stats")
def api_history_stats():
    with sqlite3.connect(DB_PATH) as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        fake  = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction='FAKE'").fetchone()[0]
        real  = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction='REAL'").fetchone()[0]
        avg_c = conn.execute("SELECT AVG(confidence) FROM predictions").fetchone()[0] or 0
    return jsonify({"total": total, "fake": fake, "real": real,
                    "avg_confidence": round(avg_c, 2)})


@app.route("/api/metrics")
def api_metrics():
    metrics = load_json("model_metrics.json") or []
    return jsonify(metrics)


@app.route("/api/stats")
def api_stats():
    stats = load_json("dataset_stats.json") or {}
    return jsonify(stats)


@app.route("/api/top-words")
def api_top_words():
    words = load_json("top_words.json") or []
    return jsonify(words[:30])


@app.route("/api/history/delete/<int:pred_id>", methods=["DELETE"])
def api_delete(pred_id):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM predictions WHERE id=?", (pred_id,))
        conn.commit()
    return jsonify({"success": True})


# ── Bootstrap ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()
    # Warm-up model
    try:
        load_model()
        print("✔  Model loaded successfully")
    except Exception as e:
        print(f"⚠  Model not found: {e}. Run train_model.py first.")
    app.run(debug=True, port=5000)
