"""Streamlit dashboard. Talks to the FastAPI service (API_URL)."""
import json
import os
from datetime import datetime
import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "")
st.set_page_config(page_title="Financial Risk Intelligence", page_icon="🛡️", layout="wide")
st.title("🛡️ Multimodal Financial Risk Intelligence")


def call(path, payload=None, method="post"):
    try:
        headers = {"X-API-Key": API_KEY} if API_KEY else {}
        r = requests.request(
            method, f"{API}{path}", json=payload, headers=headers, timeout=30
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def show_risk(res):
    c1, c2, c3 = st.columns(3)
    c1.metric("Risk score", f"{res['score']:.3f}")
    c2.metric("Decision", res["decision"])
    c3.metric("Risk tier", res["risk_tier"].upper())
    df = pd.DataFrame(res["top_factors"])
    st.subheader("Why? Top SHAP risk factors")
    st.bar_chart(df.set_index("feature")["shap"])
    st.dataframe(df, use_container_width=True)


tabs = st.tabs(["📊 Model performance", "💳 Fraud", "🏦 Credit risk", "📨 Complaints", "🗂️ Audit log"])

with tabs[0]:
    m = call("/metrics", method="get")
    if m:
        for task in ("fraud", "credit"):
            if task in m:
                st.subheader(f"{task.title()} - selected: {m[task]['selected']}")
                st.dataframe(pd.DataFrame(m[task]["results"]).T.round(4), use_container_width=True)
        for k, v in m.items():
            if k.startswith("complaints_"):
                st.subheader(f"Complaint classifier ({k.split('_')[1]})")
                st.metric("Macro F1", f"{v['macro_f1']:.3f}")
        pr = os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "fraud_pr_curve.png")
        if os.path.exists(pr):
            st.image(pr)

with tabs[1]:
    st.caption("Enter a transaction + customer behavioural context.")
    a, b = st.columns(2)
    with a:
        amount = st.number_input("Amount", 1.0, 1e7, 4200.0)
        cat = st.selectbox("Merchant category", ["gift_cards", "crypto_exchange", "electronics", "travel", "online_retail", "grocery", "fuel", "restaurant", "utilities", "pharmacy"])
        channel = st.selectbox("Channel", ["online", "mobile_app", "atm", "pos"])
        device = st.selectbox("Device", ["unknown", "android", "ios", "desktop"])
        foreign = st.checkbox("Foreign transaction", True)
        hour = st.slider("Hour of day", 0, 23, 2)
    with b:
        balance = st.number_input("Balance before", 0.0, 1e8, 6000.0)
        avg = st.number_input("Customer avg amount", 1.0, 1e6, 90.0)
        std = st.number_input("Customer std amount", 1.0, 1e6, 40.0)
        cnt = st.number_input("Txns in last 24h", 0, 100, 4)
        hrs = st.number_input("Hours since last txn", 0.0, 1e4, 0.2)
        desc = st.text_area("Description", "URGENT wire transfer to unknown beneficiary 48213")
    if st.button("Score transaction"):
        ts = datetime.now().replace(hour=hour, minute=0, second=0, microsecond=0).isoformat()
        res = call("/predict/fraud", dict(timestamp=ts, amount=amount, merchant_category=cat, channel=channel,
                                         device_type=device, is_foreign=int(foreign), balance_before=balance,
                                         description=desc, cust_avg_amount=avg, cust_std_amount=std,
                                         txn_count_24h=int(cnt), hours_since_last_txn=hrs))
        if res:
            show_risk(res)

with tabs[2]:
    a, b = st.columns(2)
    with a:
        age = st.number_input("Age", 18, 100, 34)
        inc = st.number_input("Annual income", 1000.0, 1e8, 45000.0)
        amt = st.number_input("Loan amount", 500.0, 1e8, 60000.0)
        term = st.selectbox("Term (months)", [12, 24, 36, 48, 60], 2)
        purpose = st.selectbox("Purpose", ["debt_consolidation", "home_improvement", "business", "medical", "education", "vacation"], 2)
    with b:
        cs = st.slider("Credit score", 300, 850, 590)
        dti = st.slider("Debt-to-income", 0.0, 1.0, 0.52)
        emp = st.number_input("Employment years", 0.0, 50.0, 1.0)
        dq = st.number_input("Past delinquencies", 0, 20, 3)
        notes = st.text_area("Loan officer notes", "recent job loss, seeking restructure")
    if st.button("Assess credit risk"):
        res = call("/predict/credit", dict(age=age, annual_income=inc, loan_amount=amt, term_months=term, credit_score=cs,
                                          dti=dti, employment_years=emp, num_delinquencies=int(dq), purpose=purpose, loan_notes=notes))
        if res:
            show_risk(res)

with tabs[3]:
    txt = st.text_area("Customer complaint", "There are unauthorized transactions of $1,250.00 on my account ending 4821 dated 12/03/2024. I will escalate to the regulator.")
    if st.button("Classify & extract"):
        res = call("/predict/complaint", {"text": txt})
        if res:
            st.metric("Category", res["category"], f"{res['confidence']:.1%} confidence")
            st.bar_chart(pd.Series(res["probabilities"]))
            st.json(res["analysis"])

with tabs[4]:
    rows = call("/predictions/recent", method="get")
    st.dataframe(pd.DataFrame(rows) if rows else pd.DataFrame({"info": ["No logged predictions (DB not configured or empty)"]}), use_container_width=True)
