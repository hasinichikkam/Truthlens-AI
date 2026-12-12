# TruthLens AI – AI-Powered Fake News Detection

TruthLens AI estimates whether a news headline or article **resembles** real or fake news articles it was trained on. It returns REAL or FAKE, a confidence score, and the words and phrases that pushed the result.

> **Disclaimer:** AI predictions are estimates based on learned text patterns and do not independently verify factual truth.

## Tech stack
- **Frontend:** HTML, CSS, vanilla JavaScript
- **Backend:** Python, FastAPI
- **ML:** scikit-learn (TF-IDF + Logistic Regression)
- **In progress:** fine-tuned DistilBERT comparison (results will be added)

## Project structure
```
Backend/App/    FastAPI app (main.py, predictor.py, schemas.py)
frontend/       index.html, style.css, script.js
ml/             data preparation, training, evaluation scripts
ml/saved_model/ trained baseline model and result files
```

## Results
Models were tested on held-out articles they never saw during training.

| Model | ISOT held-out accuracy | WELFake held-out accuracy |
|---|---|---|
| A: trained on ISOT only | 98.13% | 56.49% |
| B: trained on ISOT + half of WELFake | 97.19% | 89.58% |

On the 12,199 WELFake test articles (6,795 real, 5,404 fake):

| | Real articles wrongly flagged FAKE | Fake articles missed |
|---|---|---|
| Model A | 4,628 (68.1%) | 680 (12.6%) |
| Model B | 928 (13.7%) | 343 (6.3%) |

Calibration error on the WELFake test set: Model A 0.240 (overconfident), Model B 0.055.

**Data leakage finding:** On ISOT, real articles mostly come from Reuters. Before removing source tags (e.g. "(Reuters)"), accuracy was 98.99% and the top words were source names such as "reuters" and "getty images". After cleaning, ISOT accuracy was 98.13%, but the model still failed on a second dataset (56.49%), which suggests it had learned the style of its sources.

## Limitations
- The model learns **writing patterns, not facts**. A calm, official-sounding sentence with a false medical claim was classified REAL (77% confidence) in manual testing.
- Training data is mostly US political news; other topics and sources may perform worse.
- Model B was trained on half of WELFake, so its WELFake score is not a test on a completely unseen source.
- Confidence is not a guarantee of correctness.

## Datasets (not included in this repo)
- ISOT / "Fake and Real News Dataset": https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
- WELFake: https://zenodo.org/record/4561253

Place `True.csv`, `Fake.csv` and `WELFake_Dataset.csv` in `ml/data/raw/`.

## Run locally (Windows)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
cd Backend
uvicorn App.main:app --reload --port 8080
```
Then open `frontend/index.html` with VS Code Live Server.

To retrain: `python ml\train_baseline.py`, then `python ml\train_diverse.py`.