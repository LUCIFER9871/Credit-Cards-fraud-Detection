import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳")

@st.cache_resource
def load():
    return joblib.load("fraud_model.joblib")

art = load()
model, threshold, features = art["model"], art["threshold"], art["features"]

st.title("💳 Credit Card Fraud Detector")
st.caption(f"{art['model_name']} trained on 284K anonymized transactions (about 0.17% fraud). "
           f"Test PR-AUC {art['test_pr_auc']:.3f}, precision {art['test_precision']:.2f}, "
           f"recall {art['test_recall']:.2f}. Features V1 to V28 are anonymized by the dataset authors.")

tab1, tab2 = st.tabs(["Try a sample transaction", "Upload a CSV"])

with tab1:
    sample = pd.read_csv("sample_transactions.csv")
    sample.index = [f"#{i}" for i in range(len(sample))]
    pick = st.selectbox("Pick a transaction from the held-out test set", sample.index)
    row = sample.loc[[pick]]
    proba = float(model.predict_proba(row[features])[:, 1][0])
    st.metric("Fraud probability", f"{proba:.1%}")
    st.write(f"Amount: **{row['Amount'].iloc[0]:.2f}** | Decision threshold: **{threshold:.3f}**")
    if proba >= threshold:
        st.error("Flagged as FRAUD")
    else:
        st.success("Looks legitimate")
    st.caption(f"True label in the dataset: {'fraud' if int(row['Class'].iloc[0]) == 1 else 'legitimate'}")

with tab2:
    st.write("Upload a CSV with the columns: " + ", ".join(features[:3]) + ", ... , " + features[-1])
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = [c for c in features if c not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            proba = model.predict_proba(data[features])[:, 1]
            out = data.copy()
            out["fraud_probability"] = proba
            out["flagged"] = proba >= threshold
            st.write(f"{int(out['flagged'].sum())} of {len(out)} transactions flagged")
            st.dataframe(out.sort_values("fraud_probability", ascending=False).head(100))
