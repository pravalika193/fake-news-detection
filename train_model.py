"""
train_model.py – Fake News Detection ML Pipeline
Trains four classifiers, evaluates them, and saves the best model + vectorizer.
"""

import os
import pickle
import json
import warnings
import numpy as np
import pandas as pd
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

# ── NLTK resources ────────────────────────────────────────────────────────────
for resource in ["stopwords", "wordnet", "punkt", "omw-1.4"]:
    nltk.download(resource, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import re

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

# ── Text preprocessing ────────────────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """Full NLP preprocessing pipeline."""
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)
    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)
    # Remove punctuation and special characters
    text = re.sub(r"[^a-z\s]", "", text)
    # Tokenize
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
    # Remove stopwords and lemmatize
    tokens = [
        LEMMATIZER.lemmatize(t)
        for t in tokens
        if t not in STOP_WORDS and len(t) > 2
    ]
    return " ".join(tokens)


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the CSV dataset."""
    df = pd.read_csv(path)
    required = {"title", "text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns: {required}")
    df.dropna(subset=["text", "label"], inplace=True)
    df["label"] = df["label"].str.upper().str.strip()
    df = df[df["label"].isin(["REAL", "FAKE"])].reset_index(drop=True)
    print(f"Dataset loaded: {len(df)} samples")
    print(df["label"].value_counts().to_string())
    return df


# ── Feature engineering ───────────────────────────────────────────────────────

def prepare_features(df: pd.DataFrame):
    """Combine title + text, preprocess, and vectorize with TF-IDF."""
    print("\nPreprocessing text…")
    df["combined"] = (df["title"].fillna("") + " " + df["text"].fillna(""))
    df["clean_text"] = df["combined"].apply(preprocess_text)

    X = df["clean_text"]
    y = (df["label"] == "FAKE").astype(int)   # 1 = FAKE, 0 = REAL

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Fitting TF-IDF vectorizer…")
    vectorizer = TfidfVectorizer(
        max_features=10_000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    return X_train_vec, X_test_vec, y_train, y_test, vectorizer


# ── Model definitions ─────────────────────────────────────────────────────────

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "Naive Bayes":         MultinomialNB(alpha=0.1),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "SVM":                 LinearSVC(max_iter=2000, C=1.0, random_state=42),
}


# ── Evaluation helper ─────────────────────────────────────────────────────────

def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {
        "name":      name,
        "accuracy":  round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"  Accuracy : {metrics['accuracy']}%")
    print(f"  Precision: {metrics['precision']}%")
    print(f"  Recall   : {metrics['recall']}%")
    print(f"  F1 Score : {metrics['f1']}%")
    print(classification_report(y_test, y_pred, target_names=["REAL", "FAKE"]))
    return metrics


# ── Main training pipeline ────────────────────────────────────────────────────

def train():
    dataset_path = os.path.join("dataset", "news_dataset.csv")
    if not os.path.exists(dataset_path):
        print("Dataset not found – generating…")
        os.system(f"python3 dataset/generate_dataset.py")

    df = load_dataset(dataset_path)
    X_train, X_test, y_train, y_test, vectorizer = prepare_features(df)

    all_metrics = []
    trained_models = {}

    for name, model in MODELS.items():
        print(f"\nTraining {name}…")
        model.fit(X_train, y_train)
        metrics = evaluate(name, model, X_test, y_test)
        all_metrics.append(metrics)
        trained_models[name] = model

    # Pick best model by F1
    best = max(all_metrics, key=lambda m: m["f1"])
    best_model = trained_models[best["name"]]
    print(f"\n✔  Best model: {best['name']} (F1 = {best['f1']}%)")

    # Save artefacts
    os.makedirs("models", exist_ok=True)
    with open("models/fake_news_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("models/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open("models/model_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Save dataset stats
    label_counts = df["label"].value_counts().to_dict()
    stats = {
        "total_samples":  len(df),
        "real_count":     int(label_counts.get("REAL", 0)),
        "fake_count":     int(label_counts.get("FAKE", 0)),
        "best_model":     best["name"],
        "best_accuracy":  best["accuracy"],
        "best_f1":        best["f1"],
        "vocabulary_size": len(vectorizer.vocabulary_),
    }
    with open("models/dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Top words
    feature_names = vectorizer.get_feature_names_out()
    tfidf_sum = np.asarray(X_train.sum(axis=0)).flatten()
    top_idx = tfidf_sum.argsort()[-50:][::-1]
    top_words = [{"word": feature_names[i], "score": round(float(tfidf_sum[i]), 4)}
                 for i in top_idx]
    with open("models/top_words.json", "w") as f:
        json.dump(top_words, f, indent=2)

    print("\n✔  All artefacts saved to models/")
    print("    fake_news_model.pkl")
    print("    tfidf_vectorizer.pkl")
    print("    model_metrics.json")
    print("    dataset_stats.json")
    print("    top_words.json")
    return all_metrics, stats


if __name__ == "__main__":
    train()
