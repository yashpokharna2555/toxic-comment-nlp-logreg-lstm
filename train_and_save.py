from __future__ import annotations

import json
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def _ensure_nltk_stopwords() -> "set[str]":
    try:
        import nltk
        from nltk.corpus import stopwords

        try:
            return set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            return set(stopwords.words("english"))
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "NLTK stopwords not available. Install `nltk` and ensure stopwords download works."
        ) from e


STOP_WORDS = _ensure_nltk_stopwords()


def clean_text(text: str) -> str:
    """
    Match notebook cleaning steps:
    - lowercase
    - remove HTML tags
    - remove punctuation + numbers (keep letters only)
    - remove stopwords
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):  # type: ignore[unreachable]
        return ""
    text = str(text).lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [w for w in words if w not in STOP_WORDS]
    return " ".join(words)


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:
        # TensorFlow may not be installed at import time in some environments.
        pass


@dataclass
class BinaryMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]


def evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray) -> BinaryMetrics:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    return BinaryMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        confusion_matrix=confusion_matrix(y_true, y_pred).astype(int).tolist(),
    )


def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required_cols = [
        "comment_text",
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    df["toxic_final"] = df[
        ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    ].max(axis=1)
    df["clean_text"] = df["comment_text"].astype(str).apply(clean_text)

    # Drop empty cleaned text rows (rare, but avoids degenerate tokens)
    df = df[df["clean_text"].str.len() > 0].copy()
    return df


def train_logreg(
    X_train: pd.Series, y_train: pd.Series, X_test: pd.Series
) -> Tuple[Any, Any, np.ndarray, np.ndarray]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=200)
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf).astype(int)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_tfidf)[:, 1].astype(float)
    else:
        y_prob = y_pred.astype(float)

    return vectorizer, model, y_pred, y_prob


def _build_lstm_model(max_words: int, max_len: int, bidirectional: bool) -> Any:
    from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Embedding
    from tensorflow.keras.models import Sequential

    model = Sequential()
    model.add(Embedding(max_words, 128, input_length=max_len))
    if bidirectional:
        model.add(Bidirectional(LSTM(64)))
    else:
        model.add(LSTM(64))
    model.add(Dense(1, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def train_lstm_family(
    X_train: pd.Series,
    y_train: pd.Series,
    X_test: pd.Series,
    max_words: int,
    max_len: int,
    epochs: int,
    batch_size: int,
    bidirectional: bool,
) -> Tuple[Any, Any, np.ndarray, np.ndarray]:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer

    tokenizer = Tokenizer(num_words=max_words)
    tokenizer.fit_on_texts(X_train)

    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq = tokenizer.texts_to_sequences(X_test)
    X_train_pad = pad_sequences(X_train_seq, maxlen=max_len)
    X_test_pad = pad_sequences(X_test_seq, maxlen=max_len)

    model = _build_lstm_model(max_words=max_words, max_len=max_len, bidirectional=bidirectional)

    model.fit(
        X_train_pad,
        np.asarray(y_train).astype(int),
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=1,
    )

    y_prob = model.predict(X_test_pad, verbose=0).reshape(-1).astype(float)
    y_pred = (y_prob >= 0.5).astype(int)
    return tokenizer, model, y_pred, y_prob


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train and save toxic comment models.")
    parser.add_argument("--data", default="data/train.csv", help="Path to Kaggle train.csv")
    parser.add_argument("--artifacts", default="artifacts", help="Directory to save artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--max_words", type=int, default=10000)
    parser.add_argument("--max_len", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    set_seeds(args.seed)

    data_path = Path(args.data)
    artifacts_dir = Path(args.artifacts)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["toxic_final"].astype(int),
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["toxic_final"].astype(int),
    )

    # --- Logistic Regression ---
    print("\n=== Logistic Regression (TF-IDF) ===")
    lr_vectorizer, lr_model, lr_pred, lr_prob = train_logreg(X_train, y_train, X_test)
    lr_metrics = evaluate_binary(y_test.to_numpy(), lr_pred)
    print(asdict(lr_metrics))

    # Save LR artifacts
    import joblib

    joblib.dump(lr_vectorizer, artifacts_dir / "lr_vectorizer.joblib")
    joblib.dump(lr_model, artifacts_dir / "lr_model.joblib")

    # --- LSTM ---
    print("\n=== LSTM ===")
    lstm_tokenizer, lstm_model, lstm_pred, lstm_prob = train_lstm_family(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        max_words=args.max_words,
        max_len=args.max_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        bidirectional=False,
    )
    lstm_metrics = evaluate_binary(y_test.to_numpy(), lstm_pred)
    print(asdict(lstm_metrics))

    # --- BiLSTM ---
    print("\n=== BiLSTM ===")
    # Reuse the same tokenizer for both models (keeps inference consistent)
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    X_train_seq = lstm_tokenizer.texts_to_sequences(X_train)
    X_test_seq = lstm_tokenizer.texts_to_sequences(X_test)
    X_train_pad = pad_sequences(X_train_seq, maxlen=args.max_len)
    X_test_pad = pad_sequences(X_test_seq, maxlen=args.max_len)

    bilstm_model = _build_lstm_model(
        max_words=args.max_words, max_len=args.max_len, bidirectional=True
    )
    bilstm_model.fit(
        X_train_pad,
        np.asarray(y_train).astype(int),
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        verbose=1,
    )
    bilstm_prob = bilstm_model.predict(X_test_pad, verbose=0).reshape(-1).astype(float)
    bilstm_pred = (bilstm_prob >= 0.5).astype(int)
    bilstm_metrics = evaluate_binary(y_test.to_numpy(), bilstm_pred)
    print(asdict(bilstm_metrics))

    # Save tokenizer + keras models
    save_json(artifacts_dir / "tokenizer.json", json.loads(lstm_tokenizer.to_json()))
    lstm_model.save(artifacts_dir / "lstm_model.keras")
    bilstm_model.save(artifacts_dir / "bilstm_model.keras")

    metrics_out: Dict[str, Any] = {
        "meta": {
            "data": str(data_path.as_posix()),
            "seed": args.seed,
            "test_size": args.test_size,
            "max_words": args.max_words,
            "max_len": args.max_len,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "rows_used": int(len(df)),
        },
        "logreg": asdict(lr_metrics),
        "lstm": asdict(lstm_metrics),
        "bilstm": asdict(bilstm_metrics),
    }
    save_json(artifacts_dir / "metrics.json", metrics_out)

    print(f"\nSaved artifacts to: {artifacts_dir.resolve()}")


if __name__ == "__main__":
    main()

