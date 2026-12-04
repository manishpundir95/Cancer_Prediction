from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
LOCAL = BASE_DIR / "breast_cancer_dataset.csv"
URL = "https://github.com/YBIFoundation/Dataset/raw/main/Cancer.csv"
MODEL_PATH = BASE_DIR / "model.pkl"


def load_data():
    if LOCAL.exists():
        return pd.read_csv(LOCAL), str(LOCAL)
    return pd.read_csv(URL), URL


def main():
    cancer, source = load_data()

    y = cancer["diagnosis"]
    X = cancer.drop(["id", "diagnosis", "Unnamed: 32"], axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.7, random_state=2529
    )

    model = LogisticRegression(max_iter=5000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    matrix = confusion_matrix(y_test, y_pred).tolist()

    features = list(X.columns)

    artifact = {
        "model": model,
        "features": features,
        "labels": {"B": "Benign", "M": "Malignant"},
        "defaults": {f: round(float(X[f].median()), 6) for f in features},
        "ranges": {
            f: [round(float(X[f].min()), 6), round(float(X[f].max()), 6)]
            for f in features
        },
        "presets": {
            "benign": {
                f: round(float(cancer.loc[cancer["diagnosis"] == "B", f].iloc[0]), 6)
                for f in features
            },
            "malignant": {
                f: round(float(cancer.loc[cancer["diagnosis"] == "M", f].iloc[0]), 6)
                for f in features
            },
        },
        "metrics": {
            "accuracy": accuracy,
            "confusion_matrix": matrix,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "data_source": source,
        },
    }

    joblib.dump(artifact, MODEL_PATH)

    print(f"Data source : {source}")
    print(f"Train/Test  : {len(X_train)}/{len(X_test)}")
    print(f"Accuracy    : {accuracy:.6f}")
    print(f"Confusion   : {matrix}")
    print(f"Saved model : {MODEL_PATH}")


if __name__ == "__main__":
    main()
