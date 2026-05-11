"""
Hugging Face Spaces version of the Churn Predictor.

Unlike the Docker version (which calls an external FastAPI),
this is self-contained: it trains + serves the model within
the same Streamlit process. Perfect for HF Spaces free tier.
"""
import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ── Paths ──────────────────────────────────────────────────────────────────────
MODEL_PATH = Path("model.joblib")
PREPROCESSOR_PATH = Path("preprocessor.joblib")

# ── Feature schema ─────────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "tenure", "monthly_charges", "total_charges",
    "num_products", "support_tickets", "avg_session_duration_mins",
]
CATEGORICAL_FEATURES = ["contract_type", "internet_service", "payment_method"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor · HF Spaces",
    page_icon="📉",
    layout="wide",
)

st.markdown("""
<style>
.main-header { font-size:2rem; font-weight:700; color:#1f2937; }
.sub-header  { color:#6b7280; margin-bottom:1.5rem; }
.badge { display:inline-block; background:#dbeafe; color:#1d4ed8;
         padding:2px 10px; border-radius:9999px; font-size:0.8rem;
         margin:2px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ── Data generation ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def generate_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    monthly = rng.uniform(20, 120, n).round(2)
    total = (tenure * monthly + rng.normal(0, 50, n)).clip(0).round(2)
    products = rng.integers(1, 6, n)
    tickets = rng.poisson(1.5, n)
    session = rng.exponential(25, n).round(1)
    contract = rng.choice(["Month-to-month","One year","Two year"], n, p=[.55,.25,.20])
    internet = rng.choice(["DSL","Fiber optic","No"], n, p=[.35,.45,.20])
    payment  = rng.choice(["Electronic check","Mailed check","Bank transfer","Credit card"], n, p=[.35,.20,.25,.20])
    churn_p  = (.05 + .3*(contract=="Month-to-month") - .15*(tenure>36)
                + .1*(monthly>80) + .05*(tickets>2) + rng.uniform(-.05,.05,n)).clip(0,1)
    churned  = (rng.uniform(0,1,n) < churn_p).astype(int)
    return pd.DataFrame({
        "tenure":tenure,"monthly_charges":monthly,"total_charges":total,
        "num_products":products,"support_tickets":tickets,
        "avg_session_duration_mins":session,"contract_type":contract,
        "internet_service":internet,"payment_method":payment,"churned":churned,
    })

# ── Training ───────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_and_cache():
    df = generate_data()
    X_raw = df[ALL_FEATURES]
    y = df["churned"].values

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("s", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", Pipeline([("e", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES),
    ])

    X = preprocessor.fit_transform(X_raw)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    candidates = {
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    }
    if HAS_XGB:
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            scale_pos_weight=3, eval_metric="logloss", random_state=42, verbosity=0,
        )

    results = {}
    for name, m in candidates.items():
        m.fit(X_tr, y_tr)
        prob = m.predict_proba(X_te)[:,1]
        pred = m.predict(X_te)
        results[name] = {
            "model": m,
            "roc_auc": round(roc_auc_score(y_te, prob), 4),
            "f1": round(f1_score(y_te, pred, zero_division=0), 4),
            "accuracy": round(accuracy_score(y_te, pred), 4),
        }

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    return preprocessor, results[best_name]["model"], best_name, results

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">📉 Customer Churn Predictor</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">'
    '<span class="badge">XGBoost</span>'
    '<span class="badge">FastAPI</span>'
    '<span class="badge">MLflow</span>'
    '<span class="badge">Docker</span>'
    '<span class="badge">GitHub Actions</span>'
    ' &nbsp;·&nbsp; End-to-end ML Portfolio Project'
    '</p>',
    unsafe_allow_html=True,
)

# ── Load model ─────────────────────────────────────────────────────────────────
with st.spinner("🔧 Training models on first load (takes ~15 seconds)..."):
    preprocessor, model, best_name, all_results = train_and_cache()

st.success(f"✅ Model ready — **{best_name}** selected (best val ROC-AUC)")

st.divider()

# ── Layout ─────────────────────────────────────────────────────────────────────
col_input, col_result, col_info = st.columns([1.2, 1, 1.2], gap="large")

# ── Inputs ─────────────────────────────────────────────────────────────────────
with col_input:
    st.subheader("🧾 Customer Features")

    tenure = st.slider("Tenure (months)", 0, 120, 12)
    monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 500.0, 65.50, 0.5)
    total_charges = st.number_input("Total Charges ($)", 0.0, 100000.0, float(tenure * monthly_charges), 10.0)
    num_products = st.selectbox("Number of Products", [1,2,3,4,5], index=1)
    contract_type = st.selectbox("Contract Type", ["Month-to-month","One year","Two year"])
    internet_service = st.selectbox("Internet Service", ["DSL","Fiber optic","No"])
    payment_method = st.selectbox("Payment Method", ["Electronic check","Mailed check","Bank transfer","Credit card"])
    support_tickets = st.slider("Support Tickets (12 months)", 0, 20, 2)
    avg_session = st.number_input("Avg Session Duration (mins)", 0.0, 300.0, 18.5, 0.5)

    predict_btn = st.button("🔍 Predict Churn", type="primary", use_container_width=True)

# ── Result ─────────────────────────────────────────────────────────────────────
with col_result:
    st.subheader("Prediction")

    if predict_btn:
        row = pd.DataFrame([{
            "tenure": tenure, "monthly_charges": monthly_charges,
            "total_charges": total_charges, "num_products": num_products,
            "support_tickets": support_tickets, "avg_session_duration_mins": avg_session,
            "contract_type": contract_type, "internet_service": internet_service,
            "payment_method": payment_method,
        }])
        X_in = preprocessor.transform(row[ALL_FEATURES])
        pred = int(model.predict(X_in)[0])
        prob = float(model.predict_proba(X_in)[0][1])
        conf = "High" if prob > 0.75 or prob < 0.25 else "Medium" if prob > 0.6 or prob < 0.4 else "Low"

        if pred == 1:
            st.error("⚠️ **Will Churn**", icon="🚨")
        else:
            st.success("✅ **Will Not Churn**", icon="🎉")

        st.metric("Churn Probability", f"{prob:.1%}")
        st.progress(prob)

        c1, c2 = st.columns(2)
        c1.metric("Confidence", conf)
        c2.metric("Model", best_name.split()[0])

        if prob > 0.75:
            st.warning("**High risk** — immediate retention action recommended.")
        elif prob > 0.5:
            st.warning("**Moderate risk** — consider proactive outreach.")
        elif prob > 0.3:
            st.info("**Low risk** — monitor this segment.")
        else:
            st.success("**Very low risk** — customer appears stable.")
    else:
        st.info("👈 Set features and click **Predict Churn**")

# ── Model comparison ───────────────────────────────────────────────────────────
with col_info:
    st.subheader("📊 Model Comparison")
    rows = []
    for name, res in all_results.items():
        rows.append({
            "Model": ("⭐ " if name == best_name else "") + name,
            "ROC-AUC": res["roc_auc"],
            "F1": res["f1"],
            "Accuracy": res["accuracy"],
        })
    st.dataframe(
        pd.DataFrame(rows).set_index("Model"),
        use_container_width=True,
    )

    st.subheader("🔗 Full Project")
    st.markdown("""
- **GitHub**: [ml-churn-predictor](https://github.com/YOUR_USERNAME/ml-churn-predictor)
- Full FastAPI REST API with `/predict`, `/health`, `/train`
- MLflow experiment tracking UI
- Docker + Docker Compose
- GitHub Actions CI/CD
- One-click Render deployment
    """)
