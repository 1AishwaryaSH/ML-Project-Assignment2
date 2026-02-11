"""
ML Assignment 2 - BITS Pilani M.Tech AIML/DSE
Breast Cancer Wisconsin Dataset - 6 Classification Models
"""

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠ xgboost not found – using GradientBoostingClassifier as fallback")
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

# ── 1. Load Dataset ────────────────────────────────────────────────────────────
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target   # 0 = malignant, 1 = benign

print(f"Dataset shape: {df.shape}")
print(f"Class distribution:\n{df['target'].value_counts()}\n")

# ── 2. Split & Scale ───────────────────────────────────────────────────────────
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Save scaler
os.makedirs('saved_models', exist_ok=True)
with open('saved_models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save test split for app use
test_df = X_test.copy()
test_df['target'] = y_test.values
test_df.to_csv('saved_models/test_data.csv', index=False)
print("Test data saved to saved_models/test_data.csv\n")

# ── 3. Define Models ───────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=10000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes":         GaussianNB(),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost":             (XGBClassifier(use_label_encoder=False,
                                          eval_metric='logloss',
                                          random_state=42)
                            if HAS_XGB else
                            GradientBoostingClassifier(n_estimators=100, random_state=42)),
}

# Models that need scaled features
needs_scaling = {"Logistic Regression", "KNN"}

# ── 4. Train, Evaluate, Save ───────────────────────────────────────────────────
results = {}

for name, model in models.items():
    if name in needs_scaling:
        Xtr, Xte = X_train_scaled, X_test_scaled
    else:
        Xtr, Xte = X_train.values, X_test.values

    model.fit(Xtr, y_train)
    y_pred  = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    metrics = {
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "AUC":       round(roc_auc_score(y_test, y_proba), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "MCC":       round(matthews_corrcoef(y_test, y_pred), 4),
        "Confusion Matrix": confusion_matrix(y_test, y_pred).tolist(),
        "Classification Report": classification_report(
            y_test, y_pred, target_names=['Malignant', 'Benign']
        ),
    }
    results[name] = metrics

    # Save model
    safe_name = name.lower().replace(' ', '_')
    with open(f'saved_models/{safe_name}.pkl', 'wb') as f:
        pickle.dump(model, f)

    print(f"{'─'*50}")
    print(f"Model: {name}")
    print(f"  Accuracy : {metrics['Accuracy']}")
    print(f"  AUC      : {metrics['AUC']}")
    print(f"  Precision: {metrics['Precision']}")
    print(f"  Recall   : {metrics['Recall']}")
    print(f"  F1 Score : {metrics['F1']}")
    print(f"  MCC      : {metrics['MCC']}")

# Save results summary
results_df = pd.DataFrame({
    name: {k: v for k, v in m.items()
           if k not in ('Confusion Matrix', 'Classification Report')}
    for name, m in results.items()
}).T
results_df.to_csv('saved_models/results_summary.csv')
print("\n✓ All models trained and saved to saved_models/")
print("\nResults Summary:")
print(results_df.to_string())
