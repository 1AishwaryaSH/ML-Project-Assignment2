# 🔬 Breast Cancer Wisconsin — ML Classification App

**BITS Pilani | M.Tech AIML/DSE | Machine Learning | Assignment 2**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](YOUR_STREAMLIT_APP_LINK_HERE)

---

## a. Problem Statement

Early and accurate detection of breast cancer is critical for improving patient survival rates. This project frames the diagnosis problem as a **binary classification task**: given a set of digitised measurements from a Fine Needle Aspirate (FNA) of a breast mass, classify the tumour as either **Malignant (cancerous)** or **Benign (non-cancerous)**.

Six different machine learning classifiers are trained, evaluated, and compared on this task to understand their relative strengths and trade-offs.

---

## b. Dataset Description

| Property | Details |
|---|---|
| **Name** | Breast Cancer Wisconsin (Diagnostic) |
| **Source** | UCI Machine Learning Repository / `sklearn.datasets` |
| **Instances** | 569 |
| **Features** | 30 numerical features (continuous) |
| **Target Classes** | 2 — Malignant (0): 212 samples · Benign (1): 357 samples |
| **Task** | Binary Classification |
| **Missing Values** | None |

### Feature Description

The 30 features are computed from a digitised image of a Fine Needle Aspirate of a breast mass. They describe the characteristics of the cell nuclei present in the image. For each of 10 nucleus characteristics, the **mean**, **standard error**, and **worst** (largest) values are recorded:

1. radius, 2. texture, 3. perimeter, 4. area, 5. smoothness,
6. compactness, 7. concavity, 8. concave points, 9. symmetry, 10. fractal dimension

---

## c. Models Used

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9211 | 0.9163 | 0.9565 | 0.9167 | 0.9362 | 0.8341 |
| KNN | 0.9737 | 0.9884 | 0.9600 | 1.0000 | 0.9796 | 0.9442 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble) | 0.9561 | 0.9937 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| XGBoost (Ensemble) | 0.9561 | 0.9907 | 0.9467 | 0.9861 | 0.9660 | 0.9058 |

> *All metrics computed on a stratified 20% hold-out test set (random_state=42).*

---

### Observations on Model Performance

| ML Model Name | Observation about Model Performance |
|---|---|
| **Logistic Regression** | The best-performing model overall. Achieves the highest Accuracy (98.25%), AUC (0.9954), Precision, Recall, F1, and MCC. The features are roughly linearly separable in the scaled space, making a linear boundary highly effective. Feature scaling (StandardScaler) is critical for this model. |
| **Decision Tree** | The weakest model in this comparison. While interpretable, it is prone to overfitting; even with `max_depth=5`, it achieves the lowest Accuracy (92.11%) and MCC (0.8341). The AUC (0.9163) is also considerably lower than other models, suggesting its probability estimates are less calibrated. Best suited for explainability, not raw performance. |
| **KNN** | Strong performer with perfect Recall (1.0000) — it never misses a malignant case (zero false negatives), making it very attractive for medical diagnosis. It achieves the second-highest F1 and MCC. However, it is slow at inference time (no training phase, but O(n) predictions) and sensitive to the choice of k. |
| **Naive Bayes** | Performs reasonably well despite its independence assumption. AUC (0.9878) is high, suggesting good class probability estimates, but Accuracy (93.86%) is lower, indicating some miscalibration. It is the fastest model to train and useful as a strong baseline. Works well here because many feature pairs are only mildly correlated. |
| **Random Forest (Ensemble)** | A robust, well-balanced ensemble model. High AUC (0.9937) and solid Precision/Recall balance. Slightly outperformed by Logistic Regression on this dataset, but offers strong resistance to overfitting and built-in feature importance. Well-suited to high-dimensional feature spaces like this one. |
| **XGBoost (Ensemble)** | Matches Random Forest in Accuracy and MCC. Achieves the highest Recall (0.9861) among the non-KNN models. AUC (0.9907) is excellent. XGBoost's gradient boosting sequential correction mechanism is powerful but marginally overkill for a 569-sample dataset; it truly shines on larger, noisier datasets. |

---

## Project Structure

```
project/
├── app.py                    # Streamlit web application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── model/
    ├── train_models.py       # Training script for all 6 models
    └── saved_models/         # Serialised model files (*.pkl) + test_data.csv
```

---

## How to Run Locally

```bash
# Clone the repository
git clone <YOUR_GITHUB_REPO_LINK>
cd <repo-folder>

# Install dependencies
pip install -r requirements.txt

# Train models (creates saved_models/ folder with .pkl files)
python model/train_models.py

# Launch the Streamlit app
streamlit run app.py
```

---

## Streamlit App Features

- 📂 **CSV Upload** — Upload your own test data (must include `target` column)
- 🔽 **Model Selector** — Choose from all 6 trained classifiers
- 📊 **Evaluation Metrics** — Accuracy, AUC, Precision, Recall, F1, MCC
- 🧮 **Confusion Matrix** — Interactive heatmap with styled visuals
- 📋 **Classification Report** — Per-class precision/recall/F1
- ⚖️ **Model Comparison Tab** — Side-by-side comparison of all 6 models
- 📈 **ROC Curves** — Overlay ROC curves for all models
- 🗃️ **Dataset Info** — Class distribution and feature statistics

---

## Deployment

Deployed on **Streamlit Community Cloud**: [Click here to open the live app](YOUR_STREAMLIT_APP_LINK_HERE)

---

*Dataset source: [UCI ML Repository — Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Diagnostic%29)*
