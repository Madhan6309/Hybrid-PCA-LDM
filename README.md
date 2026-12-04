# Hybrid PCA-LDM Framework

A research-oriented cybersecurity intrusion detection framework combining Principal Component Analysis (PCA), a class-conditioned Latent Diffusion Model (LDM), and machine-learning classifiers.

## Project objective

This project investigates whether synthetic minority-class network traffic generated in PCA feature space can improve intrusion detection performance.

## Workflow

1. CIC-IDS2017 dataset preprocessing.
2. Selection of 69 numeric features.
3. Standardization and Incremental PCA.
4. Reduction to 33 PCA components.
5. Class-conditioned Latent Diffusion Model training.
6. Generation of 1,100 synthetic samples across 11 eligible classes.
7. Training baseline and augmented classifiers.
8. Evaluation of synthetic samples and classifier performance.
9. Streamlit application for CSV-based intrusion prediction.

## LDM configuration

| Parameter | Value |
|---|---:|
| Input dimensions | 33 |
| Classes | 15 |
| Hidden dimension | 512 |
| Time embedding | 128 |
| Class embedding | 64 |
| Residual blocks | 4 |
| Dropout | 0.1 |
| Diffusion timesteps | 1,000 |
| Training steps | 6,000 |
| Synthetic samples | 1,100 |

## Classifier evaluation

| Metric | Baseline | Augmented |
|---|---:|---:|
| Accuracy | 0.805591 | 0.804779 |
| Balanced accuracy | 0.092611 | 0.093330 |
| Macro precision | 0.139172 | 0.136934 |
| Macro recall | 0.092611 | 0.093330 |
| Macro F1 | 0.080983 | 0.085015 |
| Weighted F1 | 0.722249 | 0.722893 |

The augmented model shows a small macro F1 improvement. However, several attack classes still have zero F1 scores. Overall attack detection performance remains weak.

## Synthetic data quality

Synthetic-data quality is mixed. Some classes and features show distribution differences from real samples. Generated samples should not be assumed to be fully realistic.

## Streamlit application

The application contains three sections:

### Intrusion Detection
- Upload a compatible CIC-IDS2017 feature CSV.
- Apply saved preprocessing and PCA transformations.
- Generate baseline and augmented classifier predictions.
- View prediction distributions and download results.
- Evaluate predictions if a Label column is included.

### LDM Evaluation
- View LDM configuration and training status.
- Inspect synthetic class and feature quality reports.
- Compare baseline and augmented classifier metrics.

### Project Information
- View the project objective and workflow.

The app uses saved trained models. It does not retrain the LDM or generate new synthetic data during normal use.

## Repository structure

```text
hybrid-pca-ldm/
├── app.py
├── requirements.txt
├── README.md
├── artifacts/
├── src/
├── data/
└── models/
```

## Run locally

Install Python 3.10 or newer, then run:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd hybrid-pca-ldm
python -m venv .venv
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub.
2. Sign in to Streamlit Community Cloud using GitHub.
3. Create a new app and select the repository.
4. Set the main file path to app.py.
5. Deploy and open the generated streamlit.app URL.

## Input requirements

The uploaded CSV must contain the 69 numeric feature columns specified in artifacts/preprocessing_config.json. Column names must match. The Label column is optional and is used for evaluation.

The application processes uploaded feature CSV files. It is not a live packet-capture monitor.

## Dataset

The project uses CIC-IDS2017 MachineLearningCSV data. The raw dataset is not included in this repository. Obtain the dataset separately and follow its applicable usage terms.

## Limitations and future work

- Detection performance remains weak for several attack categories.
- Synthetic-data quality varies across classes and features.
- Four rare classes were excluded from synthetic generation.
- Generalization to other datasets and live networks has not been established.
- Future work includes improving sample quality, class balancing, classifiers, and live traffic integration.

## Research integrity

All reported metrics are based on saved project evaluation results. No unmeasured performance claims are made. Raw datasets and large training checkpoints are excluded from this repository.

---

## Live Application

The Hybrid-PCA-LDM project is deployed using Streamlit Community Cloud.

**Live Demo:** https://hybrid-pca-ldm-yogrkho9enckntzzwar9kn.streamlit.app/

**Source Code:** https://github.com/Madhan6309/Hybrid-PCA-LDM
