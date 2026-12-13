# TruthLens AI – AI-Powered Fake News Detection

TruthLens AI estimates whether a news headline or article resembles real or fake news articles it was trained on. It returns REAL or FAKE, a confidence score, and the words and phrases that pushed the result.

> **Disclaimer:** AI predictions are estimates based on learned text patterns and do not independently verify factual truth.

## Tech stack

- **Frontend:** HTML, CSS, vanilla JavaScript
- **Backend:** Python, FastAPI
- **ML:** scikit-learn (TF-IDF + Logistic Regression) and a fine-tuned DistilBERT transformer (trained on Google Colab)

## Project structure

```
Backend/App/    FastAPI app (main.py, predictor.py, schemas.py)
frontend/       index.html, style.css, script.js
ml/             data preparation, training, evaluation scripts
ml/saved_model/ trained baseline model and result files
```

## Results

Models were tested on held-out articles they never saw during training.

| Model | ISOT held-out accuracy | WELFake held-out accuracy | WELFake calibration error |
|---|---|---|---|
| A: TF-IDF, trained on ISOT only | 98.13% | 56.49% | 0.240 (overconfident) |
| B: TF-IDF, trained on ISOT + half of WELFake | 97.19% | 89.58% | 0.055 |
| C: DistilBERT, fine-tuned for 2 epochs | 99.78% | 97.93% | 0.016 |

[Model C (DistilBERT) used the same training data as Model B: ISOT plus half of WELFake, with source tags removed.]

On the 12,199 WELFake test articles (6,795 real, 5,404 fake):

| | Real articles wrongly flagged FAKE | Fake articles missed |
|---|---|---|
| Model A | 4,628 (68.1%) | 680 (12.6%) |
| Model B | 928 (13.7%) | 343 (6.3%) |
| Model C | 93 (1.4%) | 159 (2.9%) |

Calibration error is the expected calibration error (ECE) on the WELFake test set; lower is better.

**Data leakage finding:** On ISOT, real articles mostly come from Reuters. Before removing source tags (e.g. "(Reuters)"), accuracy was 98.99% and the top words were source names such as "reuters" and "getty images". After cleaning, ISOT accuracy was 98.13%, but the model still failed on a second dataset (56.49%), which suggests it had learned the style of its sources. Training on more than one source (Models B and C) fixed most of this gap.

## Limitations

- The models learn writing patterns, not facts. A calm, official-sounding sentence with a false claim can be classified REAL.
- Models B and C used part of WELFake for training, so their WELFake scores are not a test on a completely unseen source.
- Confidence is not a guarantee of correctness.
- In the WELFake file used here, label 1 means FAKE (the reverse of its Kaggle description), so the labels were flipped before training and testing.
- The DistilBERT model is about 250 MB and needs PyTorch, so it is run locally; the deployed demo uses the TF-IDF model.

## Datasets (not included in this repo)

- ISOT / "Fake and Real News Dataset": https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
- WELFake: https://zenodo.org/record/4561253

Place `True.csv`, `Fake.csv` and `WELFake_Dataset.csv` in `ml/data/raw/`.

- Live site: https://truthlens-ai.chikkamhasini.workers.dev
- Backend API: https://truthlens-ai-c8um.onrender.com
- DistilBERT model: https://huggingface.co/chikkamhasini29/truthlens-distilbert

The deployed site uses the TF-IDF baseline. The DistilBERT model runs locally because the free server has 512 MB of RAM. The first request may take up to a minute while the free server wakes up.
## Run locally (with DistilBERT)

The deployed site offers only the TF-IDF baseline. DistilBERT runs on your own computer.

1. Clone the repo and install the dependencies:
   ```
   git clone https://github.com/hasinichikkam/Truthlens-AI.git
   cd Truthlens-AI
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   pip install torch transformers
   ```
2. Get the DistilBERT model. Either place its files in `ml/saved_model/transformer/`, or set this variable before starting the server so it is downloaded from Hugging Face (about 270 MB):
   ```
   set TRANSFORMER_REPO=chikkamhasini29/truthlens-distilbert
   ```
3. Start the backend:
   ```
   cd Backend
   uvicorn App.main:app --port 8080
   ```
4. Open `http://127.0.0.1:8080/health`. It should show `"transformer": true`.
5. In VS Code, open `frontend/index.html` and click **Go Live** (Live Server extension). The page opens at `http://127.0.0.1:5500`, and `script.js` automatically connects to the local backend, so no code change is needed.
6. Choose **Transformer (DistilBERT)** in the dropdown.

The first DistilBERT request can take 10 to 60 seconds while the model loads. On Mac or Linux, use `source venv/bin/activate` instead of `venv\Scripts\activate`.
