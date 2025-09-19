# Sentiment-Analysis_intern 💬

End-to-end sentiment analysis pipeline built during my internship at **Bedo Company**.  
It collects text (Twitter/Reddit), preprocesses it, trains deep-learning models (LSTM / Dense), evaluates accuracy & fairness, and explains predictions with **LIME**.

---

## 🧭 Overview

This repository contains:
- **Data collection & labeling** (`fetch_data.py`, `label_data.py`, `config.py`)
- **Preprocessing** (`preprocess.py`, `balance_data.py`)
- **Training** (`train_model.py`) → saves models: `sentiment_model.h5`, `sentiment_lstm.h5`, and artifacts (`tokenizer.pkl`, `vectorizer.pkl`)
- **Inference** (`predict.py`) to classify new text
- **Evaluation** (`evaluate.py`) with standard metrics
- **Fairness checks** (`fairness_eval.py`)
- **Interpretability** (`interpret_model.py`) — generates **LIME** HTML/PNG (`lime_explanation.html`, `lime_explanation.png`)
- Packaged datasets/artifacts: `train_data.pkl`, `test_data.pkl`, `all_texts.pkl`, `all_labels.pkl`, `label_encoder.pkl`

---

## 📂 Project Structure

SENTIMENT_ANANALYSIS/
│── balance_data.py # handle class imbalance / resampling
│── config.py # config (paths, API keys via env vars)
│── evaluate.py # accuracy, precision, recall, F1, ROC
│── fairness_eval.py # subgroup & bias metrics
│── fetch_data.py # scrape/collect raw text (Twitter/Reddit)
│── interpret_model.py # LIME explanations (HTML/PNG)
│── label_data.py # build labeled dataset
│── predict.py # load .h5 + tokenizer/vectorizer → predict
│── preprocess.py # clean text: tokenize, stopwords, lemmatize
│── train_model.py # trains baseline & LSTM, saves .h5
│
│── sentiment_model.h5 # baseline NN
│── sentiment_lstm.h5 # LSTM model
│── tokenizer.pkl # Keras tokenizer
│── vectorizer.pkl # classical ML vectorizer (e.g., TF-IDF)
│── label_encoder.pkl # label ↔ id mapping
│── train_data.pkl # cached train set
│── test_data.pkl # cached test set
│── all_texts.pkl / all_labels.pkl
│
│── lime_explanation.html # LIME report
│── lime_explanation.png # LIME visualization
│── raw_response.json # sample raw API output (sanitized)
│── requirements.txt





> ⚠️ Sensitive credentials (API keys) must come from **environment variables** (see `config.py`), not committed to Git.

---

## ⚙️ Setup

```bash
# Windows PowerShell / CMD
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt


🧹 Preprocess & Balance
# Clean text, build splits, serialize datasets
python preprocess.py

# Optional: fix class imbalance (undersample/oversample)
python balance_data.py


🏗️ Train Models
# Trains baseline NN and/or LSTM; saves .h5 + artifacts (.pkl)
python train_model.py


Artifacts written:

sentiment_model.h5, sentiment_lstm.h5

tokenizer.pkl, vectorizer.pkl, label_encoder.pkl

🔮 Inference
# Predict sentiment for a text or a file of texts
python predict.py --text "I love this project!"
# or
python predict.py --file path\to\texts.txt

📊 Evaluate
python evaluate.py


Outputs accuracy / precision / recall / F1; can also dump confusion matrices.

⚖️ Fairness & Explainability
# LIME explanations for individual predictions
python interpret_model.py --text "Example sentence for explanation"
# Evaluate fairness across subgroups (gendered words, etc.)
python fairness_eval.py


Results:

lime_explanation.html (interactive)

lime_explanation.png (static figure)

🔒 Configuration

Set environment variables for any external APIs used in fetch_data.py:

set TWITTER_BEARER_TOKEN=your_token_here
set REDDIT_CLIENT_ID=xxx
set REDDIT_CLIENT_SECRET=yyy
set REDDIT_USER_AGENT=appname/1.0


(Use export on Linux/Mac.)

✅ Requirements

Install via:

pip install -r requirements.txt


Typical packages: tensorflow or torch, scikit-learn, pandas, numpy, nltk, lime, matplotlib.