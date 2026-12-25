from pathlib import Path
import pandas as pd
import requests
import streamlit as st

# URLs for API endpoints (Hugging Face Spaces Backend v1.1.0)
SINGLE_PREDICT_URL = "https://amakxy-credit-card-fraud-detection-api.hf.space/predict"
BATCH_PREDICT_URL = "https://amakxy-credit-card-fraud-detection-api.hf.space/predict_batch"
HEALTH_URL = "https://amakxy-credit-card-fraud-detection-api.hf.space/health"

REQUIRED_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
SAMPLE_CSV_PATH = Path(__file__).parent / "sample_transactions.csv"

# Authentic sample rows from Kaggle Credit Card Fraud Detection dataset
SAMPLE_NORMAL = {
    "Time": 0.0,
    "V1": -1.3598071336738, "V2": -0.0727811733098497, "V3": 2.53634673796914,
    "V4": 1.37815522427443, "V5": -0.338320769942518, "V6": 0.462387777762292,
    "V7": 0.239598554061257, "V8": 0.0986979012610507, "V9": 0.363786969611213,
    "V10": 0.0907941719789316, "V11": -0.551599533260813, "V12": -0.617800855762348,
    "V13": -0.991389847235408, "V14": -0.311169353699879, "V15": 1.46817697209427,
    "V16": -0.470400525259478, "V17": 0.207971241929242, "V18": 0.0257905801985591,
    "V19": 0.403992960255733, "V20": 0.251412098239705, "V21": -0.018306777944153,
    "V22": 0.277837575558899, "V23": -0.110473910188767, "V24": 0.0669280749146731,
    "V25": 0.128539358273528, "V26": -0.189114843888824, "V27": 0.133558376740387,
    "V28": -0.0210530534538215,
    "Amount": 149.62,
}

SAMPLE_FRAUD = {
    "Time": 406.0,
    "V1": -2.3122265423263, "V2": 1.95199201064158, "V3": -1.60985073229769,
    "V4": 3.9979055875468, "V5": -0.522187864667764, "V6": -1.42654531920595,
    "V7": -2.53738730624579, "V8": 1.39165724829804, "V9": -2.77008927719433,
    "V10": -2.77227214465915, "V11": 3.20203320709635, "V12": -2.89990738849473,
    "V13": -0.595221881324605, "V14": -4.28925378244217, "V15": 0.389724120274487,
    "V16": -1.14074717980657, "V17": -2.83005567450437, "V18": -0.0168224681808257,
    "V19": 0.416955705037907, "V20": 0.126910559061474, "V21": 0.517232370861764,
    "V22": -0.0350493686052974, "V23": -0.465211076182388, "V24": 0.320198198514526,
    "V25": 0.0445191674731724, "V26": 0.177839798284401, "V27": 0.261145002567677,
    "V28": -0.143275874698919,
    "Amount": 0.0,
}

st.set_page_config(page_title="Fraud Detection System", layout="wide")
st.title("Credit Card Fraud Detection Portal")
st.write("Real-time anomaly detection engine powered by XGBoost (SMOTE + AUPRC) and FastAPI.")

with st.sidebar:
    st.header("System Links & Status")
    st.markdown(f"**Backend API:** `{SINGLE_PREDICT_URL.rsplit('/', 1)[0]}`")
    if st.button("Check Backend API Status"):
        try:
            r = requests.get(HEALTH_URL, timeout=15)
            if r.status_code == 200:
                st.success("Backend API is online and ready.")
            else:
                st.warning(f"Backend responded with status {r.status_code}. It may still be waking up.")
        except requests.exceptions.RequestException:
            st.warning("Backend API is waking up or unreachable. Wait 15–20 seconds and try again.")
    st.markdown("---")
    st.markdown("[Frontend GitHub](https://github.com/amakzy/End-to-End-Credit-Card-Fraud-Detection)")
    st.markdown("[Backend GitHub](https://github.com/amakzy/End-to-End-Credit-Card-Fraud-Detection-Backend)")
    st.markdown("[Hugging Face API Space](https://huggingface.co/spaces/Amakxy/credit_card_fraud_detection_api)")

with st.expander("How to Test This App (Reviewer Guide)", expanded=True):
    st.markdown("""
    **Option 1 — Single Transaction (Manual Entry tab):**
    1. Click **Load Sample Normal Transaction** or **Load Sample Fraud Transaction** to auto-fill all 30 features (`Time`, `V1`–`V28`, `Amount`).
    2. Click **Run Detection** to view the classification and fraud probability.

    **Option 2 — Batch CSV Prediction (Batch CSV Upload tab):**
    1. Click **Run Demo on Built-in Sample CSV** to test immediately on 5 real dataset rows (**Rows 1–3: Normal**, **Rows 4–5: Fraud**), **OR**
    2. Click **Download Sample CSV**, then upload it into the file uploader and click **Scan transactions**.
    """)

def run_batch_prediction(df: pd.DataFrame):
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        st.error(f"CSV is missing required columns: {missing_cols}")
        return

    with st.spinner("Processing transactions via FastAPI backend..."):
        try:
            payload_df = df[REQUIRED_COLS].copy()
            if payload_df.isnull().any().any():
                st.warning("Missing values found in uploaded CSV; replacing NaNs with 0.0.")
                payload_df = payload_df.fillna(0.0)

            payload = {"transactions": payload_df.to_dict(orient="records")}
            response = requests.post(BATCH_PREDICT_URL, json=payload, timeout=300)
            response.raise_for_status()

            results = response.json()
            predictions = results["predictions"]
            probabilities = results["probabilities"]

            result_df = df.copy()
            result_df["Is_Fraud_Prediction"] = predictions
            result_df["Prediction_Label"] = result_df["Is_Fraud_Prediction"].map({1: "FRAUD", 0: "Normal"})
            result_df["Fraud_Probability"] = [round(p, 4) for p in probabilities]

            fraud_count = int(result_df["Is_Fraud_Prediction"].sum())
            m1, m2 = st.columns(2)
            m1.metric("Total Transactions Scanned", len(result_df))
            m2.metric("Fraudulent Transactions Detected", fraud_count)

            def highlight_fraud(row):
                is_fraud = row.Is_Fraud_Prediction == 1
                return ["background-color: #ffcccc; color: black" if is_fraud else "" for _ in row]

            st.dataframe(result_df.style.apply(highlight_fraud, axis=1), use_container_width=True)

        except requests.exceptions.Timeout:
            st.error("Request timed out. The Hugging Face backend may be waking up or the CSV is too large—please retry in 15 seconds.")
        except requests.exceptions.RequestException as e:
            st.error(f"API Connection Error: {e}")
            if e.response is not None:
                st.error(f"Server response: {e.response.text}")

tab1, tab2 = st.tabs(["Manual Entry", "Batch CSV Upload"])

# --- TAB 1: Manual Entry ---
with tab1:
    st.header("Manual Transaction Entry")

    # Initialize session_state with a valid normal sample on first load
    for col, val in SAMPLE_NORMAL.items():
        if col not in st.session_state:
            st.session_state[col] = float(val)

    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        if st.button("Load Sample Normal Transaction", use_container_width=True):
            for col, val in SAMPLE_NORMAL.items():
                st.session_state[col] = float(val)
    with pcol2:
        if st.button("Load Sample Fraud Transaction", use_container_width=True):
            for col, val in SAMPLE_FRAUD.items():
                st.session_state[col] = float(val)
    with pcol3:
        if st.button("Reset Fields to 0", use_container_width=True):
            for col in REQUIRED_COLS:
                st.session_state[col] = 0.0

    with st.form("manual_form"):
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("Time (Seconds)", format="%.2f", key="Time")
        with col2:
            st.number_input("Amount ($)", format="%.2f", key="Amount")

        st.write("PCA Features (V1 - V28)")
        cols = st.columns(4)
        for i in range(1, 29):
            with cols[(i - 1) % 4]:
                st.number_input(f"V{i}", format="%.8f", key=f"V{i}")

        submit_btn = st.form_submit_button("Run Detection")

        if submit_btn:
            payload = {col: float(st.session_state[col]) for col in REQUIRED_COLS}
            try:
                response = requests.post(SINGLE_PREDICT_URL, json=payload, timeout=30)
                response.raise_for_status()
                result = response.json()

                if result["prediction"] == 1:
                    st.error(f"{result['message']} (Fraud Probability: {result['probability']:.4f})")
                else:
                    st.success(f"{result['message']} (Fraud Probability: {result['probability']:.4f})")
            except requests.exceptions.Timeout:
                st.warning("Request timed out. The free Hugging Face backend may be waking up—please wait 15 seconds and click 'Run Detection' again.")
            except requests.exceptions.RequestException as e:
                st.error(f"API Connection Error: {e}")

# --- TAB 2: Batch CSV Upload ---
with tab2:
    st.header("Batch CSV Prediction")

    if SAMPLE_CSV_PATH.exists():
        bcol1, bcol2 = st.columns(2)
        with bcol1:
            run_demo_btn = st.button("Run Demo on Built-in Sample CSV (5 Rows)", use_container_width=True)
        with bcol2:
            with open(SAMPLE_CSV_PATH, "rb") as f:
                st.download_button(
                    label="Download Sample CSV (sample_transactions.csv)",
                    data=f,
                    file_name="sample_transactions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        if run_demo_btn:
            sample_df = pd.read_csv(SAMPLE_CSV_PATH)
            st.write("Running batch prediction on `sample_transactions.csv` (Rows 1–3: Normal, Rows 4–5: Fraud):")
            run_batch_prediction(sample_df)

    st.markdown("---")
    uploaded_file = st.file_uploader("Or upload your own transaction CSV (e.g., sample_transactions.csv or creditcard.csv)", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write(f"Preview of first 5 rows ({len(df)} total transactions):")
        st.dataframe(df.head(), use_container_width=True)

        if st.button(f"Scan all {len(df)} transactions"):
            run_batch_prediction(df)
