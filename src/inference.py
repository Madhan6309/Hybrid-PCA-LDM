
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class HybridPCALDMInference:
    """Inference using the saved PCA and trained classifier artifacts."""

    def __init__(self, artifact_dir="artifacts"):
        self.artifact_dir = Path(artifact_dir)

        def load_pickle(filename):
            path = self.artifact_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"Required artifact not found: {path}")
            return joblib.load(path)

        self.pca_scaler = load_pickle("pca_scaler.pkl")
        self.pca = load_pickle("incremental_pca.pkl")
        self.classifier_scaler = load_pickle("classifier_scaler.pkl")
        self.baseline_model = load_pickle("baseline_classifier.pkl")
        self.augmented_model = load_pickle("augmented_classifier.pkl")

        with open(self.artifact_dir / "preprocessing_config.json") as f:
            self.preprocessing_config = json.load(f)

        with open(self.artifact_dir / "class_mapping.json") as f:
            self.class_mapping = json.load(f)

        self.features = self.preprocessing_config["features"]
        self.median_values = self.preprocessing_config.get("median_values", {})
        self.target_column = self.preprocessing_config.get(
            "target_column", "Label"
        )

        if len(self.features) != 69:
            raise ValueError(
                f"Expected 69 configured features, found {len(self.features)}"
            )

        if self.pca_scaler.n_features_in_ != 69:
            raise ValueError("Saved PCA scaler does not accept 69 features.")

        if self.pca.n_features_in_ != 69:
            raise ValueError("Saved PCA model does not accept 69 features.")

        if self.classifier_scaler.n_features_in_ != 33:
            raise ValueError("Classifier scaler does not accept 33 features.")

    def prepare_features(self, dataframe):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        duplicated = dataframe.columns[dataframe.columns.duplicated()].tolist()
        if duplicated:
            raise ValueError(f"Duplicate column names found: {duplicated}")

        missing = [col for col in self.features if col not in dataframe.columns]
        if missing:
            preview = ", ".join(missing[:10])
            raise ValueError(
                f"Dataset is missing {len(missing)} required CIC-IDS2017 "
                f"features. Missing examples: {preview}"
            )

        # Keep exactly the feature order used during PCA training.
        X = dataframe.loc[:, self.features].copy()

        for col in self.features:
            X[col] = pd.to_numeric(X[col], errors="coerce")

        X = X.replace([np.inf, -np.inf], np.nan)

        # Use the saved training medians for the two known rate features.
        for col, median in self.median_values.items():
            if col in X.columns:
                X[col] = X[col].fillna(median)

        remaining_missing = X.isna().sum()
        remaining_missing = remaining_missing[remaining_missing > 0]

        if not remaining_missing.empty:
            details = remaining_missing.to_dict()
            raise ValueError(
                "Missing or non-numeric values remain in required features. "
                f"Please clean the input data. Details: {details}"
            )

        values = X.to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError("Input contains non-finite feature values.")

        return values

    def transform(self, dataframe):
        X = self.prepare_features(dataframe)

        # Exact saved preprocessing and dimensionality-reduction sequence.
        X_scaled = self.pca_scaler.transform(X)
        X_pca_all = self.pca.transform(X_scaled)
        X_pca_33 = X_pca_all[:, :33]
        X_classifier = self.classifier_scaler.transform(X_pca_33)

        if not np.isfinite(X_classifier).all():
            raise ValueError("Transformed features contain non-finite values.")

        return X_classifier

    def predict(self, dataframe):
        X = self.transform(dataframe)

        baseline_predictions = self.baseline_model.predict(X)
        augmented_predictions = self.augmented_model.predict(X)

        results = pd.DataFrame(index=dataframe.index)
        results["Baseline_Prediction"] = baseline_predictions
        results["Augmented_Prediction"] = augmented_predictions
        results["Prediction_Agreement"] = (
            results["Baseline_Prediction"]
            == results["Augmented_Prediction"]
        )

        return results
