"""
Streamlit frontend for the Customer Churn Prediction API.

Run:
    streamlit run streamlit_app.py
"""
import streamlit as st
import requests
import os
import json

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
PREDICT_URL = f"{API_BASE}/api/v1/predict"
HEALTH_URL  = f"{API_BASE}/api/v1/health"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1f2937; margin-bottom: 0.25rem; }
    .sub-header  { color: #6b7280; font-size: 1rem; margin-bottom: 2rem; }
    .metric-card {
        background: #f9fafb; border-radius: 12px; padding: 1.2rem;
        border: 1px solid #e5e7eb; text-align: center;
    }
    .churn-yes   { color: #dc2626; font-size: 1.6rem; font-weight: 700; }
    .churn-no    { color: #16a34a; font-size: 1.6rem; font-weight: 700; }
    .prob-bar    { height: 12px; border-radius: 6px; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown('<p class="main-header">📉 Customer Churn Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">End-to-end ML pipeline · XGBoost · FastAPI · MLflow · Docker</p>', unsafe_allow_html=True)

with col_h2:
    try:
        health = requests.get(HEALTH_URL, timeout=3).json()
        status_icon = "🟢" if health.get("model_loaded") else "🟡"
        st.metric("API Status", f"{status_icon} {health.get('status', 'unknown').upper()}")
        st.caption(f"Model v{health.get('model_version', '?')}")
    except Exception:
        st.metric("API Status", "🔴 OFFLINE")
        st.caption("Cannot reach API")

st.divider()

# ── Sidebar — feature inputs ───────────────────────────────────────────────────
with st.sidebar:
    st.header("🧾 Customer Features")
    st.caption("Adjust inputs below and click **Predict**.")

    st.subheader("📊 Account Details")
    tenure = st.slider("Tenure (months)", 0, 120, 12)
    monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 500.0, 65.50, step=0.5)
    total_charges = st.number_input(
        "Total Charges ($)", 0.0, 100000.0,
        float(tenure * monthly_charges), step=10.0,
    )
    num_products = st.selectbox("Number of Products", [1, 2, 3, 4, 5], index=1)

    st.subheader("🛠️ Service Details")
    contract_type = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"],
    )
    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"],
    )
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    )

    st.subheader("📞 Support")
    support_tickets = st.slider("Support Tickets (12 months)", 0, 20, 2)
    avg_session_mins = st.number_input("Avg Session Duration (mins)", 0.0, 300.0, 18.5, step=0.5)

    predict_btn = st.button("🔍 Predict Churn", type="primary", use_container_width=True)

# ── Main panel ─────────────────────────────────────────────────────────────────
col_res, col_info = st.columns([1, 1], gap="large")

with col_res:
    st.subheader("Prediction Result")

    if predict_btn:
        payload = {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "num_products": num_products,
            "support_tickets": support_tickets,
            "avg_session_duration_mins": avg_session_mins,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
        }

        with st.spinner("Running inference..."):
            try:
                resp = requests.post(PREDICT_URL, json=payload, timeout=10)
                resp.raise_for_status()
                result = resp.json()

                churn = result["prediction"] == 1
                prob  = result["churn_probability"]
                conf  = result["confidence"]
                label = result["churn_label"]

                # ── Verdict ────────────────────────────────────────────────────
                if churn:
                    st.error(f"⚠️  **{label}**", icon="🚨")
                else:
                    st.success(f"✅  **{label}**", icon="🎉")

                # ── Probability gauge ──────────────────────────────────────────
                st.metric("Churn Probability", f"{prob:.1%}", delta=None)
                progress_color = "red" if churn else "green"
                st.progress(prob)

                # ── KPI row ────────────────────────────────────────────────────
                k1, k2, k3 = st.columns(3)
                k1.metric("Confidence", conf)
                k2.metric("Model v", result["model_version"])
                k3.metric("Score", f"{prob:.4f}")

                # ── Interpretation ─────────────────────────────────────────────
                st.subheader("💡 Interpretation")
                if prob > 0.75:
                    st.warning("**High churn risk.** Immediate retention action recommended.")
                elif prob > 0.50:
                    st.warning("**Moderate churn risk.** Consider a proactive outreach.")
                elif prob > 0.30:
                    st.info("**Low churn risk.** Monitor this customer segment.")
                else:
                    st.success("**Very low churn risk.** Customer appears stable.")

                # ── Raw JSON ───────────────────────────────────────────────────
                with st.expander("View raw API response"):
                    st.json(result)

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to the API. Is the FastAPI server running?")
            except requests.exceptions.HTTPError as e:
                st.error(f"API error {e.response.status_code}: {e.response.text}")
            except Exception as e:
                st.error(f"Unexpected error: {e}")
    else:
        st.info("👈 Configure customer features in the sidebar and click **Predict Churn**.")

with col_info:
    st.subheader("ℹ️ About This Project")
    st.markdown("""
This is a **production-ready ML portfolio project** demonstrating the full MLOps lifecycle:

| Layer | Stack |
|---|---|
| **Model** | XGBoost · Random Forest · Logistic Regression |
| **Tracking** | MLflow experiment tracking |
| **API** | FastAPI · Pydantic validation |
| **Frontend** | Streamlit |
| **Infra** | Docker · Docker Compose |
| **Deploy** | Render / Railway / AWS |

**Feature Engineering**
- Numeric: `tenure`, `monthly_charges`, `total_charges`, `num_products`, `support_tickets`, `avg_session_duration`
- Categorical: `contract_type`, `internet_service`, `payment_method`

**Best Model Selection**
Trained on synthetic customer data (5,000 records), models are evaluated on validation ROC-AUC.
The best-performing model is persisted and loaded at API startup.
    """)

    st.subheader("🔗 API Endpoints")
    st.code(f"""
GET  {API_BASE}/api/v1/health
POST {API_BASE}/api/v1/predict
POST {API_BASE}/api/v1/train
GET  {API_BASE}/docs
    """, language="bash")

    st.subheader("📦 Try via cURL")
    st.code("""
curl -X POST http://localhost:8000/api/v1/predict \\
  -H "Content-Type: application/json" \\
  -d '{
    "tenure": 12,
    "monthly_charges": 65.5,
    "total_charges": 786.0,
    "num_products": 2,
    "support_tickets": 3,
    "avg_session_duration_mins": 18.5,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check"
  }'
    """, language="bash")
