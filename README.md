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
├── public/
│   └── assets/
│       └── style.css           # static assets served by Vercel CDN
├── .python-version             # Python version for Vercel
├── vercel.json                 # Vercel function configuration
├── requirements.txt            # runtime dependencies
├── requirements-dev.txt        # runtime + notebook
└── README.md
```

## Setup

Runtime only (for the web app):

```powershell
pip install -r requirements.txt
```

Everything, including the notebook:

```powershell
pip install -r requirements-dev.txt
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

## Deploy on Vercel

The app is ready for Vercel's zero-config Flask support: Flask runs as a single
serverless function, so no gunicorn/waitress or start command is needed.

1. Push this repository to GitHub.
2. Go to https://vercel.com/new and import the repository.
3. Keep the framework preset as **Flask** and leave Build/Output/Start commands empty.
4. Click **Deploy**. Vercel installs `requirements.txt`, bundles `model.pkl`, and
   serves `public/**` from its CDN.
5. Verify the deployment:

```powershell
Invoke-RestMethod https://<your-project>.vercel.app/api/health
```

Notes:

- `.python-version` pins Python 3.13.
- `model.pkl` is required at runtime and is included in the function bundle.
- The dataset CSV is only needed to retrain, so it is excluded from deployments.
- No environment variables are required.

## Disclaimer

This project is an educational demonstration and must not be used as a medical
diagnostic device. Always consult a qualified healthcare professional.
