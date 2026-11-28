"""Reproduce the two logistic fits from the coursework (offline only)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

EARLY = [
    "Admission grade", "Age at enrollment", "Tuition fees up to date", "Debtor",
    "Scholarship holder", "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
]
FULL = EARLY + ["Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)"]


def train(csv_path):
    data = pd.read_csv(csv_path, sep=";")
    data.columns = data.columns.str.strip()
    data = data[data["Target"] != "Enrolled"].copy()
    target = (data["Target"] == "Dropout").astype(int)

    # Split before fitting either scaler; preserve the notebook's row and feature order.
    trval, test, y_trval, y_test = train_test_split(
        data[FULL], target, test_size=0.2, random_state=42, stratify=target)
    train_rows, validation, y_train, _ = train_test_split(
        trval, y_trval, test_size=0.2, random_state=42, stratify=y_trval)

    models = {}
    for model_id, order in (("first-semester", EARLY), ("two-semesters", FULL)):
        scaler = StandardScaler().fit(train_rows[order])
        model = LogisticRegression().fit(scaler.transform(train_rows[order]), y_train)
        assert model.classes_.tolist() == [0, 1]
        prob = model.predict_proba(scaler.transform(test[order]))[:, 1]
        label = (prob >= 0.5).astype(int)
        metrics = [
            accuracy_score(y_test, label), precision_score(y_test, label),
            recall_score(y_test, label), f1_score(y_test, label), roc_auc_score(y_test, prob),
        ]
        print(f"{model_id}: accuracy / precision / recall / F1 / AUC = " +
              " / ".join(f"{v:.3f}" for v in metrics))

        models[model_id] = {
            "features": order,
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "coefficients": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]),
        }

    return {
        "format": 1, "positive_class": "Dropout",
        "dataset_sha256": sha256(csv_path.read_bytes()).hexdigest(),
        "sklearn_version": sklearn.__version__,
        "split_rows": [len(train_rows), len(validation), len(test)],
        "models": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Original semicolon-delimited UCI data.csv")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("models.json"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(train(args.csv), indent=2) + "\n", encoding="utf-8")
