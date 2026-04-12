# Toxic Text Classifier

PyTorch baseline for multi-label toxic comment classification on the Jigsaw toxic comment dataset.

## What This Project Does

The model predicts six labels for each comment:

- `toxic`
- `severe_toxic`
- `obscene`
- `threat`
- `insult`
- `identity_hate`

The current baseline uses:

- `TfidfVectorizer` with `max_features=20000` and bigrams
- a small MLP in PyTorch
- `BCEWithLogitsLoss` for multi-label classification
- validation `micro F1` and `macro F1`
- early stopping based on `macro F1`

## Results

Best validation results from training reached approximately:

- `micro F1`: `0.698`
- `macro F1`: `0.535`

This gap suggests the model is stronger on frequent labels and weaker on rarer ones, which is expected for a simple TF-IDF + MLP baseline.

## Project Structure

```text
.
|-- dataset/
|   |-- train.csv
|   `-- test.csv
|-- main.py
|-- best_toxic_model.pt
|-- tfidf_vectorizer.joblib
`-- README.md
```

## Setup

Create and activate a virtual environment, then install dependencies.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dependencies

Dependencies are listed in `requirements.txt`.

## Training

Run:

```powershell
python main.py
```

Training will:

- build TF-IDF features
- train the MLP classifier
- evaluate on a validation split
- save the best checkpoint to `best_toxic_model.pt`
- save the fitted vectorizer to `tfidf_vectorizer.joblib`

## Saved Artifacts

### `best_toxic_model.pt`

Contains:

- `model_state_dict`
- `input_size`
- `hidden_size`
- `output_size`
- `label_columns`
- `threshold`

### `tfidf_vectorizer.joblib`

Contains the fitted `TfidfVectorizer` required to transform raw text before inference.

## Notes

- The split is stratified by the `toxic` label as a simple baseline rather than full multi-label stratification.
- The project is intended as a learning baseline for PyTorch and multi-label classification, not a production moderation system.
