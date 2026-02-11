"""
ML Assignment 2 - BITS Pilani M.Tech AIML/DSE
Breast Cancer Wisconsin - Interactive Classification App
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report, roc_curve
)
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Breast Cancer ML Classifier",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }
    .main { background-color: #0d1117; }
    .stApp { background-color: #0d1117; }

    .metric-card {
        background: linear-gradient(135deg, #1a2233 0%, #1e2d40 100%);
        border: 1px solid #2d4a6e;
        border-radius: 10px;
        padding: 18px 20px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,120,255,0.1);
    }
    .metric-card .metric-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        color: #7aa2c8;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 6px;
    }
    .metric-card .metric-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.8rem;
        font-weight: 600;
        color: #58a6ff;
    }
    .metric-card .metric-value.good { color: #3fb950; }
    .metric-card .metric-value.warn { color: #d29922; }

    .section-header {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        color: #7aa2c8;
        text-transform: uppercase;
        letter-spacing: 2px;
        border-bottom: 1px solid #2d4a6e;
        padding-bottom: 8px;
        margin-bottom: 16px;
    }
    .stSelectbox label { color: #c9d1d9 !important; }
    .stFileUploader label { color: #c9d1d9 !important; }

    h1 { color: #e6edf3 !important; font-family: 'IBM Plex Sans', sans-serif !important; }
    h2, h3 { color: #c9d1d9 !important; }
    p, li { color: #8b949e !important; }

    .highlight-box {
        background: #161b22;
        border-left: 3px solid #58a6ff;
        border-radius: 4px;
        padding: 12px 16px;
        margin: 12px 0;
    }
    .tag {
        display: inline-block;
        background: #1f3a5f;
        color: #58a6ff;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        padding: 2px 8px;
        border-radius: 12px;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)


# ── Helper: Train or Load Models ───────────────────────────────────────────────
@st.cache_resource(show_spinner="Training models on Breast Cancer dataset...")
def get_trained_models():
    """Train all 6 models on the Breast Cancer Wisconsin dataset."""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    model_zoo = {
        "Logistic Regression": LogisticRegression(max_iter=10000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
        "KNN":                 KNeighborsClassifier(n_neighbors=7),
        "Naive Bayes":         GaussianNB(),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost":             (XGBClassifier(use_label_encoder=False,
                                              eval_metric='logloss', random_state=42)
                                if HAS_XGB else
                                GradientBoostingClassifier(n_estimators=100, random_state=42)),
    }
    needs_scaling = {"Logistic Regression", "KNN"}
    trained = {}

    for name, model in model_zoo.items():
        Xtr = X_train_sc if name in needs_scaling else X_train.values
        model.fit(Xtr, y_train)
        trained[name] = model

    return trained, scaler, X_test, y_test, data.feature_names


def compute_metrics(model, X_test_raw, y_test, scaler, model_name):
    needs_scaling = {"Logistic Regression", "KNN"}
    Xte = scaler.transform(X_test_raw) if model_name in needs_scaling else X_test_raw.values

    y_pred  = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    return {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "AUC":       roc_auc_score(y_test, y_proba),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1":        f1_score(y_test, y_pred, zero_division=0),
        "MCC":       matthews_corrcoef(y_test, y_pred),
        "y_pred":    y_pred,
        "y_proba":   y_proba,
    }


def color_metric(val):
    if val >= 0.95: return "good"
    if val >= 0.90: return ""
    return "warn"


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 Configuration")
    st.markdown("---")

    st.markdown('<div class="section-header">Model Selection</div>', unsafe_allow_html=True)
    model_options = [
        "Logistic Regression", "Decision Tree", "KNN",
        "Naive Bayes", "Random Forest", "XGBoost"
    ]
    selected_model = st.selectbox("Choose a classifier", model_options)

    st.markdown("---")
    st.markdown('<div class="section-header">Upload Test Data (CSV)</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload CSV (must include 30 features + target column)",
        type=["csv"],
        help="Upload the test_data.csv from saved_models/ folder"
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-family: IBM Plex Mono, monospace; font-size: 0.65rem; color: #484f58;'>
    BITS Pilani · M.Tech AIML/DSE<br>
    Machine Learning · Assignment 2<br>
    Dataset: Breast Cancer Wisconsin<br>
    Models: 6 · Features: 30 · Instances: 569
    </div>
    """, unsafe_allow_html=True)


# ── Main Content ───────────────────────────────────────────────────────────────
st.markdown("# 🔬 Breast Cancer Wisconsin Classifier")
st.markdown("""
<p>
Binary classification on the 
<strong style='color:#58a6ff'>Breast Cancer Wisconsin Dataset</strong> — 
569 instances · 30 numerical features · predicting 
<span class='tag'>Malignant</span> vs <span class='tag'>Benign</span> tumours.
</p>
""", unsafe_allow_html=True)

# Load models
trained_models, scaler, X_test_default, y_test_default, feature_names = get_trained_models()

# Determine data source
if uploaded_file is not None:
    try:
        user_df = pd.read_csv(uploaded_file)
        if 'target' not in user_df.columns:
            st.error("❌ Uploaded CSV must contain a 'target' column.")
            X_eval = X_test_default
            y_eval = y_test_default
        else:
            X_eval = user_df.drop('target', axis=1)
            y_eval = user_df['target']
            st.success(f"✅ Uploaded data: {len(user_df)} rows, {X_eval.shape[1]} features")
    except Exception as e:
        st.error(f"Error reading file: {e}")
        X_eval = X_test_default
        y_eval = y_test_default
else:
    X_eval = X_test_default
    y_eval = y_test_default
    st.info("ℹ️ Using default test split (20% of dataset). Upload a CSV via the sidebar to use your own data.")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Single Model", "⚖️ Compare All Models", "📈 ROC Curves", "📋 Dataset Info"])

# ══ TAB 1: Single Model ════════════════════════════════════════════════════════
with tab1:
    st.markdown(f"### Results — {selected_model}")

    model = trained_models[selected_model]
    metrics = compute_metrics(model, X_eval, y_eval, scaler, selected_model)

    # Metric cards
    metric_names = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    cols = st.columns(6)
    for col, m in zip(cols, metric_names):
        val = metrics[m]
        css_class = color_metric(val)
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{m}</div>
            <div class="metric-value {css_class}">{val:.4f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_cm, col_cr = st.columns([1, 1])

    with col_cm:
        st.markdown('<div class="section-header">Confusion Matrix</div>', unsafe_allow_html=True)
        cm = confusion_matrix(y_eval, metrics["y_pred"])
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Malignant', 'Benign'],
            yticklabels=['Malignant', 'Benign'],
            ax=ax, linewidths=0.5, linecolor='#21262d',
            annot_kws={"size": 14, "weight": "bold", "color": "white"}
        )
        ax.set_xlabel('Predicted', color='#8b949e', fontsize=10)
        ax.set_ylabel('Actual', color='#8b949e', fontsize=10)
        ax.set_title(f'{selected_model}', color='#e6edf3', fontsize=11, pad=12)
        ax.tick_params(colors='#8b949e')
        plt.tight_layout()
        st.pyplot(fig)

    with col_cr:
        st.markdown('<div class="section-header">Classification Report</div>', unsafe_allow_html=True)
        report = classification_report(
            y_eval, metrics["y_pred"],
            target_names=['Malignant', 'Benign'],
            output_dict=True
        )
        report_df = pd.DataFrame(report).T.round(4)
        st.dataframe(
            report_df.style.background_gradient(cmap='Blues', subset=['precision','recall','f1-score']),
            use_container_width=True
        )


# ══ TAB 2: Compare All Models ══════════════════════════════════════════════════
with tab2:
    st.markdown("### Model Comparison")

    all_results = []
    for name in model_options:
        m = trained_models[name]
        res = compute_metrics(m, X_eval, y_eval, scaler, name)
        all_results.append({
            "Model": name,
            "Accuracy": round(res["Accuracy"], 4),
            "AUC": round(res["AUC"], 4),
            "Precision": round(res["Precision"], 4),
            "Recall": round(res["Recall"], 4),
            "F1": round(res["F1"], 4),
            "MCC": round(res["MCC"], 4),
        })

    compare_df = pd.DataFrame(all_results).set_index("Model")

    # Styled table
    st.dataframe(
        compare_df.style
            .background_gradient(cmap='YlGn', subset=["Accuracy","AUC","F1","MCC"])
            .format("{:.4f}"),
        use_container_width=True,
        height=280
    )

    # Bar chart comparison
    st.markdown('<div class="section-header" style="margin-top:20px">Visual Comparison</div>', unsafe_allow_html=True)
    metric_sel = st.selectbox("Select metric to visualise", ["Accuracy","AUC","Precision","Recall","F1","MCC"], key="bar_metric")

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    colors = ['#58a6ff' if n != selected_model else '#3fb950' for n in compare_df.index]
    bars = ax.barh(compare_df.index, compare_df[metric_sel], color=colors, edgecolor='#21262d', height=0.55)

    for bar, val in zip(bars, compare_df[metric_sel]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', ha='left', color='#c9d1d9', fontsize=9)

    ax.set_xlabel(metric_sel, color='#8b949e')
    ax.set_xlim(0, 1.08)
    ax.set_title(f'{metric_sel} — All Models', color='#e6edf3', fontsize=12)
    ax.tick_params(colors='#8b949e')
    ax.spines[:].set_color('#21262d')
    plt.tight_layout()
    st.pyplot(fig)


# ══ TAB 3: ROC Curves ══════════════════════════════════════════════════════════
with tab3:
    st.markdown("### ROC Curves — All Models")

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    palette = ['#58a6ff','#3fb950','#d29922','#f78166','#bc8cff','#79c0ff']
    for (name, color) in zip(model_options, palette):
        m = trained_models[name]
        res = compute_metrics(m, X_eval, y_eval, scaler, name)
        fpr, tpr, _ = roc_curve(y_eval, res["y_proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={res['AUC']:.4f})", color=color, lw=2)

    ax.plot([0,1],[0,1], 'k--', color='#484f58', lw=1)
    ax.set_xlabel('False Positive Rate', color='#8b949e', fontsize=10)
    ax.set_ylabel('True Positive Rate', color='#8b949e', fontsize=10)
    ax.set_title('ROC Curves', color='#e6edf3', fontsize=13)
    ax.legend(loc='lower right', fontsize=8, labelcolor='#c9d1d9',
              facecolor='#161b22', edgecolor='#21262d')
    ax.tick_params(colors='#8b949e')
    ax.spines[:].set_color('#21262d')
    plt.tight_layout()
    st.pyplot(fig)


# ══ TAB 4: Dataset Info ════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Breast Cancer Wisconsin Dataset")

    col1, col2, col3, col4 = st.columns(4)
    for col, (label, val) in zip([col1,col2,col3,col4], [
        ("Instances","569"), ("Features","30"), ("Classes","2"), ("Task","Binary")
    ]):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    data = load_breast_cancer()
    df_full = pd.DataFrame(data.data, columns=data.feature_names)
    df_full['target'] = data.target

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">Class Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 3))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')
        counts = df_full['target'].value_counts().sort_index()
        ax.bar(['Malignant (0)','Benign (1)'], counts.values,
               color=['#f78166','#3fb950'], edgecolor='#21262d', width=0.5)
        ax.set_ylabel('Count', color='#8b949e')
        ax.tick_params(colors='#8b949e')
        ax.spines[:].set_color('#21262d')
        for i, v in enumerate(counts.values):
            ax.text(i, v+3, str(v), ha='center', color='#c9d1d9', fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)

    with col_b:
        st.markdown('<div class="section-header">Feature Statistics (first 8)</div>', unsafe_allow_html=True)
        st.dataframe(
            df_full.iloc[:, :8].describe().round(3),
            use_container_width=True,
            height=220
        )

    st.markdown('<div class="section-header" style="margin-top:16px">Feature Names</div>', unsafe_allow_html=True)
    feat_cols = st.columns(5)
    for i, feat in enumerate(data.feature_names):
        feat_cols[i % 5].markdown(f"<span class='tag'>{feat}</span>", unsafe_allow_html=True)
