
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.inference import HybridPCALDMInference


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_DIR / "artifacts"


st.set_page_config(
    page_title="Hybrid PCA-LDM | Cyber IDS",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Hybrid PCA-LDM Framework")
st.caption(
    "PCA-based dimensionality reduction, class-conditioned latent diffusion "
    "and machine-learning intrusion detection"
)


@st.cache_resource
def load_inference():
    return HybridPCALDMInference(str(ARTIFACT_DIR))


def read_json(filename):
    path = ARTIFACT_DIR / filename
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_csv(filename):
    path = ARTIFACT_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


with st.sidebar:
    st.header("Project navigation")
    page = st.radio(
        "Choose a section",
        [
            "Intrusion Detection",
            "LDM Evaluation",
            "Project Information",
        ],
    )

    st.divider()
    st.caption("Dataset: CIC-IDS2017")
    st.caption("Input features: 69")
    st.caption("PCA features used by classifiers: 33")
    st.caption("Target classes: 15")


# Load model artifacts
try:
    inference = load_inference()
except Exception as exc:
    st.error(f"Could not load the trained model artifacts: {exc}")
    st.stop()


if page == "Intrusion Detection":
    st.header("Network Traffic Intrusion Detection")

    st.write(
        "Upload a CIC-IDS2017-compatible CSV file. The application applies "
        "the saved preprocessing, PCA transformation and trained classifiers."
    )

    uploaded = st.file_uploader(
        "Upload network traffic CSV",
        type=["csv"],
    )

    max_rows = st.number_input(
        "Maximum rows to process",
        min_value=100,
        max_value=200000,
        value=50000,
        step=5000,
        help="Use a smaller value for limited-memory environments.",
    )

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded, low_memory=False, nrows=int(max_rows))

            st.success(
                f"Loaded {len(df):,} rows and {len(df.columns):,} columns."
            )

            with st.expander("Preview uploaded dataset"):
                st.dataframe(df.head(10), use_container_width=True)

            if st.button("Run intrusion detection", type="primary"):
                with st.spinner("Applying saved PCA and classifiers..."):
                    predictions = inference.predict(df)

                st.session_state["predictions"] = predictions
                st.session_state["uploaded_data"] = df

            predictions = st.session_state.get("predictions")
            previous_data = st.session_state.get("uploaded_data")

            if predictions is not None and previous_data is not None:
                if len(predictions) == len(df):
                    st.divider()
                    st.subheader("Prediction results")

                    agreement = predictions["Prediction_Agreement"].mean()

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Rows analysed", f"{len(predictions):,}")
                    c2.metric(
                        "Model agreement",
                        f"{agreement * 100:.2f}%",
                    )
                    c3.metric(
                        "Different predictions",
                        f"{int((~predictions['Prediction_Agreement']).sum()):,}",
                    )

                    model_choice = st.selectbox(
                        "Select prediction output to inspect",
                        ["Augmented classifier", "Baseline classifier"],
                    )

                    prediction_column = (
                        "Augmented_Prediction"
                        if model_choice == "Augmented classifier"
                        else "Baseline_Prediction"
                    )

                    output = previous_data.copy()
                    output["Baseline_Prediction"] = predictions[
                        "Baseline_Prediction"
                    ].values
                    output["Augmented_Prediction"] = predictions[
                        "Augmented_Prediction"
                    ].values
                    output["Prediction_Agreement"] = predictions[
                        "Prediction_Agreement"
                    ].values

                    st.subheader("Predicted class distribution")
                    counts = (
                        predictions[prediction_column]
                        .value_counts()
                        .rename_axis("Predicted Class")
                        .reset_index(name="Samples")
                    )

                    fig = px.bar(
                        counts,
                        x="Predicted Class",
                        y="Samples",
                        title=f"{model_choice} prediction distribution",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    st.subheader("Prediction preview")
                    st.dataframe(
                        output.head(100),
                        use_container_width=True,
                    )

                    st.download_button(
                        "Download all prediction results",
                        data=output.to_csv(index=False).encode("utf-8"),
                        file_name="hybrid_pca_ldm_predictions.csv",
                        mime="text/csv",
                    )

                    if "Label" in previous_data.columns:
                        st.divider()
                        st.subheader("Evaluation against uploaded labels")

                        valid = previous_data["Label"].notna()
                        y_true = previous_data.loc[valid, "Label"].astype(str)

                        for model_title, column in [
                            ("Baseline classifier", "Baseline_Prediction"),
                            ("Augmented classifier", "Augmented_Prediction"),
                        ]:
                            y_pred = predictions.loc[
                                valid, column
                            ].astype(str)

                            accuracy = accuracy_score(y_true, y_pred)
                            balanced = balanced_accuracy_score(y_true, y_pred)
                            macro_f1 = f1_score(
                                y_true,
                                y_pred,
                                average="macro",
                                zero_division=0,
                            )

                            st.markdown(f"**{model_title}**")
                            m1, m2, m3 = st.columns(3)
                            m1.metric("Accuracy", f"{accuracy:.4f}")
                            m2.metric("Balanced accuracy", f"{balanced:.4f}")
                            m3.metric("Macro F1", f"{macro_f1:.4f}")

                            report = classification_report(
                                y_true,
                                y_pred,
                                output_dict=True,
                                zero_division=0,
                            )
                            st.dataframe(
                                pd.DataFrame(report).T,
                                use_container_width=True,
                            )

                            labels = sorted(
                                set(y_true.unique()) | set(y_pred.unique())
                            )
                            matrix = confusion_matrix(
                                y_true,
                                y_pred,
                                labels=labels,
                            )
                            matrix_df = pd.DataFrame(
                                matrix,
                                index=labels,
                                columns=labels,
                            )
                            st.write("Confusion matrix")
                            st.dataframe(
                                matrix_df,
                                use_container_width=True,
                            )

                        st.caption(
                            "Evaluation metrics are calculated from the labels "
                            "in the uploaded file. Results depend on the supplied "
                            "data and should not be interpreted as a guarantee "
                            "of real-world network detection performance."
                        )
                else:
                    st.info(
                        "Upload a new file and run detection to refresh results."
                    )

        except Exception as exc:
            st.error(f"Unable to process this dataset: {exc}")


elif page == "LDM Evaluation":
    st.header("Latent Diffusion Model Evaluation")

    status = read_json("ldm_training_status.json")
    config = read_json("ldm_model_config.json")

    c1, c2, c3 = st.columns(3)
    c1.metric("Training steps", f"{status.get('global_step', 'N/A')}")
    c2.metric("Input dimensions", f"{config.get('input_dim', 'N/A')}")
    c3.metric("Diffusion timesteps", f"{config.get('diffusion_timesteps', 'N/A')}")

    st.subheader("Training configuration")
    if config:
        st.json(config)

    if status:
        st.subheader("Training status")
        st.json(status)

    evaluation = read_csv("ldm_evaluation_results.csv")
    if not evaluation.empty:
        st.subheader("Diffusion noise-prediction evaluation")
        st.dataframe(evaluation, use_container_width=True)

    quality = read_csv("synthetic_class_quality_report.csv")
    if not quality.empty:
        st.subheader("Synthetic data class quality")
        st.dataframe(quality, use_container_width=True)

        if "Class" in quality.columns and "Mean_Absolute_SMD" in quality.columns:
            fig = px.bar(
                quality,
                x="Class",
                y="Mean_Absolute_SMD",
                title="Mean absolute standardized mean difference by class",
            )
            st.plotly_chart(fig, use_container_width=True)

        if "Class" in quality.columns and "Mean_KS_Statistic" in quality.columns:
            fig = px.bar(
                quality,
                x="Class",
                y="Mean_KS_Statistic",
                title="Mean KS statistic by class",
            )
            st.plotly_chart(fig, use_container_width=True)

    feature_quality = read_csv("synthetic_feature_quality_report.csv")
    if not feature_quality.empty:
        st.subheader("Synthetic feature quality report")
        st.dataframe(feature_quality, use_container_width=True)

    comparison = read_csv("model_comparison.csv")
    if not comparison.empty:
        st.subheader("Baseline versus augmented classifier")
        st.dataframe(comparison, use_container_width=True)

    classwise = read_csv("classwise_f1_comparison.csv")
    if not classwise.empty:
        st.subheader("Class-wise F1 comparison")
        st.dataframe(classwise, use_container_width=True)

    st.warning(
        "Synthetic-data quality is mixed across classes and features. "
        "The saved evaluation reports should be considered alongside classifier "
        "metrics; generated samples are not guaranteed to represent real attacks."
    )


elif page == "Project Information":
    st.header("About the Hybrid PCA-LDM Project")

    st.markdown(
        """
        ### Project objective

        Develop a hybrid machine-learning framework for network intrusion
        detection using dimensionality reduction and class-conditioned
        latent diffusion-based synthetic data generation.

        ### Main workflow

        1. CIC-IDS2017 network traffic dataset
        2. Data cleaning and feature selection
        3. Standardization of 69 input features
        4. Incremental PCA transformation
        5. Retention of 33 PCA features for classifier input
        6. Class-conditioned latent diffusion model training
        7. Synthetic minority-class sample generation
        8. Baseline and augmented classifier evaluation
        9. Intrusion prediction through this application

        ### Models

        - Baseline: saved SGDClassifier trained on real training data
        - Augmented: saved SGDClassifier trained using the augmented training data
        - Diffusion: class-conditioned residual MLP noise-prediction model

        ### Important limitations

        - The application expects the original CIC-IDS2017 feature columns.
        - Predictions depend on the quality and representativeness of input data.
        - The saved experimental evaluation shows limited overall improvement
          from augmentation; accuracy alone is not sufficient to judge performance.
        - This is a research prototype, not a production network security system.
        """
    )
