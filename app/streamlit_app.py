from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import streamlit as st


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
    text = str(text).lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [w for w in words if w not in STOP_WORDS]
    return " ".join(words)


@st.cache_resource
def load_artifacts(artifacts_dir: str) -> Dict[str, Any]:
    artifacts = {}
    base = Path(artifacts_dir)

    # Logistic Regression
    import joblib

    artifacts["lr_vectorizer"] = joblib.load(base / "lr_vectorizer.joblib")
    artifacts["lr_model"] = joblib.load(base / "lr_model.joblib")

    # Tokenizer (tokenizer_from_json expects a JSON string, not a dict)
    tokenizer_json_str = (base / "tokenizer.json").read_text(encoding="utf-8")
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    artifacts["tokenizer"] = tokenizer_from_json(tokenizer_json_str)

    # Keras models
    from tensorflow.keras.models import load_model

    artifacts["lstm_model"] = load_model(base / "lstm_model.keras")
    artifacts["bilstm_model"] = load_model(base / "bilstm_model.keras")

    # Metrics (optional)
    metrics_path = base / "metrics.json"
    if metrics_path.exists():
        artifacts["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        artifacts["metrics"] = None

    return artifacts


def predict_logreg(vectorizer: Any, model: Any, text_clean: str) -> float:
    X = vectorizer.transform([text_clean])
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(X)[0, 1])
    if hasattr(model, "decision_function"):
        # Fallback: sigmoid(decision)
        z = float(model.decision_function(X)[0])
        return float(1.0 / (1.0 + np.exp(-z)))
    pred = int(model.predict(X)[0])
    return float(pred)


def predict_keras(tokenizer: Any, model: Any, text_clean: str, max_len: int) -> float:
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    seq = tokenizer.texts_to_sequences([text_clean])
    pad = pad_sequences(seq, maxlen=max_len)
    prob = float(model.predict(pad, verbose=0).reshape(-1)[0])
    return prob


def render_prediction(label: str, prob: float, threshold: float) -> None:
    pred = 1 if prob >= threshold else 0
    st.write(f"**{label}**")
    st.write(f"- **Probability (toxic=1)**: `{prob:.4f}`")
    st.write(f"- **Prediction**: `{pred}` ({'toxic' if pred == 1 else 'non-toxic'})")


def main() -> None:
    st.set_page_config(page_title="Toxic Comment Classifier", layout="centered")
    st.title("Toxic Comment Classification (Try it)")

    st.markdown(
        "Paste a comment below and choose a model to predict **toxic_final** (binary)."
    )

    artifacts_dir = st.sidebar.text_input("Artifacts folder", value="artifacts")
    max_len = st.sidebar.number_input("Max length (padding)", min_value=10, max_value=500, value=100, step=10)
    threshold = st.sidebar.slider("Toxic threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
    model_choice = st.sidebar.selectbox(
        "Model",
        ["All", "Logistic Regression (TF-IDF)", "LSTM", "BiLSTM"],
        index=0,
    )

    with st.sidebar.expander("Show saved metrics (from training)", expanded=False):
        try:
            artifacts = load_artifacts(artifacts_dir)
            metrics = artifacts.get("metrics")
            if metrics:
                st.json(metrics)
            else:
                st.caption("No `metrics.json` found in artifacts folder.")
        except Exception as e:
            st.caption(f"Artifacts not loaded yet: {e}")

    comment = st.text_area("Comment text", height=160, placeholder="Type or paste a comment here...")

    col1, col2 = st.columns([1, 1])
    with col1:
        run_btn = st.button("Predict", type="primary", use_container_width=True)
    with col2:
        st.button("Clear", use_container_width=True, on_click=lambda: st.session_state.update({"_clear": True}))

    if st.session_state.get("_clear"):
        st.session_state["_clear"] = False
        st.rerun()

    if not run_btn:
        return

    if not comment.strip():
        st.warning("Please enter a comment.")
        return

    try:
        artifacts = load_artifacts(artifacts_dir)
    except Exception as e:
        st.error(
            "Could not load artifacts. Run `python train_and_save.py` first to generate the `artifacts/` folder."
        )
        st.exception(e)
        return

    text_clean = clean_text(comment)
    if not text_clean:
        st.warning("After cleaning, the text became empty. Try a different comment.")
        return

    st.subheader("Results")

    if model_choice in ("All", "Logistic Regression (TF-IDF)"):
        prob = predict_logreg(artifacts["lr_vectorizer"], artifacts["lr_model"], text_clean)
        render_prediction("Logistic Regression", prob, threshold)
        st.divider()

    if model_choice in ("All", "LSTM"):
        prob = predict_keras(artifacts["tokenizer"], artifacts["lstm_model"], text_clean, max_len=max_len)
        render_prediction("LSTM", prob, threshold)
        st.divider()

    if model_choice in ("All", "BiLSTM"):
        prob = predict_keras(artifacts["tokenizer"], artifacts["bilstm_model"], text_clean, max_len=max_len)
        render_prediction("BiLSTM", prob, threshold)


if __name__ == "__main__":
    main()

