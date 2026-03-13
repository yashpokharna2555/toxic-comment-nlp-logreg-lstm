# Toxic Comment Classification (Binary)

This project classifies comments as **toxic** / **non-toxic** using three models:

- Logistic Regression (TF-IDF)
- LSTM
- Bidirectional LSTM

Your notebook is kept **unchanged** in `notebooks/toxic_comment_project.ipynb`.  
On top of that, this repo includes a simple **Streamlit app** to try many comments quickly.

## Folder structure

```
ML_Project_Toxic_Comment_Classification/
├── data/
│   └── train.csv
├── notebooks/
│   └── toxic_comment_project.ipynb
├── app/
│   └── streamlit_app.py
├── train_and_save.py
├── artifacts/              # generated after training
├── requirements.txt
└── README.md
```

## Dataset

Download Kaggle Jigsaw dataset and place:

- `data/train.csv`

Columns used:
`comment_text`, `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`

Binary label:
`toxic_final = 1` if any toxicity column is 1, else `0`.

## Setup

Create and activate a virtual environment (recommended), then:

```bash
pip install -r requirements.txt
```

## Train models once (creates `artifacts/`)

Run:

```bash
python train_and_save.py
```

This will:
- Train all 3 models
- Print evaluation metrics
- Save artifacts to `artifacts/`:
  - `lr_vectorizer.joblib`, `lr_model.joblib`
  - `tokenizer.json`
  - `lstm_model.keras`, `bilstm_model.keras`
  - `metrics.json`

## Run the Streamlit app (try comments)

After training artifacts exist:

```bash
streamlit run app/streamlit_app.py
```

In the UI you can:
- Paste any comment
- Choose a model (or run all)
- See predicted label + probability

## Notes

- First run may download NLTK stopwords automatically.
- Training LSTM/BiLSTM can take a few minutes depending on CPU/GPU.

