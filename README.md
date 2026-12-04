# Breast Cancer Prediction

A small Flask web app that serves a logistic regression model trained on the
Wisconsin Breast Cancer dataset. Enter the 30 cell-nucleus measurements and the
app returns a Benign / Malignant prediction with a confidence score.

## Project layout

```
cancer_prediction/
├── breast_cancer_dataset.csv   # dataset (local copy, used first)
├── Cancer_Prediction.ipynb     # tutorial notebook (local CSV, URL fallback)
├── train_model.py              # trains the model and writes model.pkl
├── model.pkl                   # serialized model + feature order + metadata
├── app.py                      # Flask app
├── templates/
│   ├── index.html              # input form
│   └── result.html             # prediction result
├── static/
│   └── style.css
├── requirements.txt
└── README.md
```

## Setup

```powershell
pip install -r requirements.txt
```

## Train the model

```powershell
python train_model.py
```

Expected output:

```
Data source : ...\breast_cancer_dataset.csv
Train/Test  : 398/171
Accuracy    : 0.959064
Confusion   : [[97, 5], [2, 67]]
Saved model : ...\model.pkl
```

## Run the web app

```powershell
python app.py
```

Open http://127.0.0.1:5000 in your browser. Use the preset buttons to load a
benign or malignant sample, or edit any value, then click **Predict Diagnosis**.

## JSON API

`POST /api/predict` accepts a JSON object containing all 30 feature names.

```powershell
$body = Get-Content sample.json -Raw
Invoke-RestMethod -Uri http://127.0.0.1:5000/api/predict -Method Post -Body $body -ContentType "application/json"
```

Response:

```json
{
  "diagnosis": "Malignant",
  "confidence": 100.0,
  "probabilities": { "Benign": 0.0, "Malignant": 100.0 }
}
```

`GET /api/health` returns the service status and model accuracy.

## Notebook

```powershell
jupyter notebook Cancer_Prediction.ipynb
```

The notebook reads `breast_cancer_dataset.csv` when present and falls back to the
online CSV at the original GitHub URL otherwise.

## Disclaimer

This project is an educational demonstration and must not be used as a medical
diagnostic device. Always consult a qualified healthcare professional.
