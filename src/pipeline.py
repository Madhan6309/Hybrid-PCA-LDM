import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from src.preprocessing import build_preprocessor
from src.pca_model import create_pca
from src.intrusion_classifier import create_classifier

def run_baseline_pipeline(df, target_column, test_size=0.2,
                          pca_variance=0.95, model_name="Random Forest"):
    if target_column not in df.columns:
        raise ValueError("Selected target column does not exist.")
    data = df.copy()
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[target_column])
    if data[target_column].nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")

    y = data[target_column].astype(str)
    X = data.drop(columns=[target_column])
    # Drop columns that contain no information.
    X = X.loc[:, X.nunique(dropna=False) > 1]
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after removing constant columns.")

    # Split before fitting preprocessing/PCA to prevent test-set leakage.
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    preprocessor = build_preprocessor(X_train)
    X_train_prep = preprocessor.fit_transform(X_train)
    X_test_prep = preprocessor.transform(X_test)

    if X_train_prep.shape[1] < 2:
        raise ValueError("PCA requires at least two encoded features.")
    pca = create_pca(pca_variance)
    X_train_pca = pca.fit_transform(X_train_prep)
    X_test_pca = pca.transform(X_test_prep)

    model = create_classifier(model_name)
    model.fit(X_train_pca, y_train)
    predictions = model.predict(X_test_pca)

    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, predictions, labels=labels)
    report = classification_report(
        y_test, predictions, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "metrics": {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
            "recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
            "f1": f1_score(y_test, predictions, average="weighted", zero_division=0),
        },
        "report": report,
        "confusion_matrix": cm,
        "pca_components": int(pca.n_components_),
        "original_features": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
