"""Synthetic data generator (transactions, loans, complaints).

Real banking data is confidential, so this module generates realistic synthetic
data with signal in BOTH structured and text fields (plus label noise) so that
multimodal modelling is meaningful. To use real data (Kaggle credit-card fraud,
Lending Club, CFPB complaints) save CSVs with the same column names in data/raw/.
"""
import argparse
import numpy as np
import pandas as pd
from src.config import DATA_DIR, SEED

CATEGORIES = ["grocery", "fuel", "restaurant", "electronics", "travel", "utilities",
              "gift_cards", "crypto_exchange", "online_retail", "pharmacy"]
CHANNELS = ["pos", "online", "atm", "mobile_app"]
DEVICES = ["android", "ios", "desktop", "unknown"]
MERCHANTS = ["Amazon", "Walmart", "ShellFuel", "Netflix", "BigBazaar", "Uber", "Zomato", "Apollo", "Croma", "AirIndia"]

LEGIT_DESC = [
    "POS purchase at {m} store", "Monthly bill payment to {m}", "Card payment {m} ref {r}",
    "Recurring subscription {m}", "ATM cash withdrawal near home branch",
    "Salary-linked UPI transfer to {m}", "Online order {m} delivery confirmed",
]
FRAUD_DESC = [
    "URGENT wire transfer to unknown beneficiary {r}", "Multiple rapid attempts {m} card not present",
    "Gift card bulk purchase {m} verify immediately", "Crypto top-up new payee overseas {r}",
    "Test charge small amount then large {m} unusual device",
    "Account takeover suspected password reset then transfer {r}",
    "International purchase {m} billing address mismatch",
]


def _desc(templates, rng):
    t = templates[rng.integers(len(templates))]
    return t.format(m=MERCHANTS[rng.integers(len(MERCHANTS))], r=int(rng.integers(10000, 99999)))


def _hour_probs():
    w = np.array([1, 1, 1, 1, 1, 2, 4, 6, 8, 9, 9, 9, 9, 9, 8, 8, 8, 9, 9, 8, 6, 4, 2, 1], float)
    return w / w.sum()


def make_transactions(n=60000, n_customers=2500, fraud_rate=0.015, seed=SEED):
    rng = np.random.default_rng(seed)
    cust = rng.integers(1, n_customers + 1, n)
    is_fraud = (rng.random(n) < fraud_rate).astype(int)
    cust_scale = rng.lognormal(4.0, 0.5, n_customers + 1)[cust]
    amount = rng.lognormal(np.log(cust_scale), 0.6)
    amount = np.where(is_fraud == 1, amount * rng.uniform(2, 10, n), amount).round(2)

    day = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    hour = np.where(is_fraud == 1, rng.choice([0, 1, 2, 3, 4, 23, 22, 14], n), rng.choice(24, n, p=_hour_probs()))
    ts = day + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(rng.integers(0, 3600, n), unit="s")

    fraud_cat = rng.choice(["gift_cards", "crypto_exchange", "electronics", "travel", "online_retail", "grocery"], n)
    cat = np.where(is_fraud == 1, fraud_cat, rng.choice(CATEGORIES, n))
    channel = np.where(is_fraud == 1, rng.choice(CHANNELS, n, p=[.1, .5, .15, .25]), rng.choice(CHANNELS, n, p=[.4, .25, .15, .2]))
    device = np.where(is_fraud == 1, rng.choice(DEVICES, n, p=[.25, .15, .25, .35]), rng.choice(DEVICES, n, p=[.45, .35, .17, .03]))
    is_foreign = np.where(is_fraud == 1, rng.random(n) < 0.45, rng.random(n) < 0.04).astype(int)
    balance = (amount * rng.uniform(1.0, 40, n))
    balance = np.where(is_fraud == 1, amount * rng.uniform(1.0, 6.0, n), balance).round(2)

    # text: mostly informative, with label noise in both directions
    desc = []
    for f in is_fraud:
        use_fraud = (rng.random() < 0.75) if f == 1 else (rng.random() < 0.03)
        desc.append(_desc(FRAUD_DESC if use_fraud else LEGIT_DESC, rng))

    df = pd.DataFrame(dict(customer_id=cust, timestamp=ts, amount=amount, merchant_category=cat,
                           channel=channel, device_type=device, is_foreign=is_foreign,
                           balance_before=balance, description=desc, is_fraud=is_fraud))
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", np.arange(1, len(df) + 1))
    return df


def make_loans(n=15000, seed=SEED):
    rng = np.random.default_rng(seed + 1)
    age = rng.integers(21, 66, n)
    income = rng.lognormal(10.8, 0.5, n).round(0)
    loan_amount = (income * rng.uniform(0.2, 2.0, n)).round(0)
    term = rng.choice([12, 24, 36, 48, 60], n)
    credit_score = np.clip(rng.normal(680, 70, n), 300, 850).round(0)
    dti = np.clip(rng.normal(0.32, 0.12, n), 0.02, 0.9).round(3)
    emp_years = np.clip(rng.exponential(5, n), 0, 40).round(1)
    delinq = rng.poisson(0.4, n)
    purpose = rng.choice(["debt_consolidation", "home_improvement", "business", "medical", "education", "vacation"], n)
    logit = (-2.3 + 0.007 * (650 - credit_score) + 3.0 * (dti - 0.3) + 0.5 * delinq
             + 0.8 * (loan_amount / income - 0.8) - 0.04 * emp_years + 0.4 * (purpose == "business")
             + rng.normal(0, .6, n))
    default = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    risky = ["struggling with payments, may need extension", "recent job loss, seeking restructure",
             "multiple credit lines opened recently", "urgent cash need, medical emergency"]
    safe = ["stable salaried employment, planned expense", "consolidating higher-interest cards, steady income",
            "home renovation funded partly from savings", "tuition fee, co-signer available"]
    notes = []
    for d in default:
        use_risky = (rng.random() < 0.5) if d == 1 else (rng.random() < 0.08)
        notes.append((risky if use_risky else safe)[rng.integers(4)])
    df = pd.DataFrame(dict(age=age, annual_income=income, loan_amount=loan_amount, term_months=term,
                           credit_score=credit_score, dti=dti, employment_years=emp_years,
                           num_delinquencies=delinq, purpose=purpose, loan_notes=notes, default=default))
    df.insert(0, "loan_id", np.arange(1, n + 1))
    return df


COMPLAINT_TEMPLATES = {
    "credit_card": [
        "I was charged an annual fee of ${a} on my credit card ending {l4} on {d} even though I was told it was waived.",
        "My credit card limit was reduced without notice and interest of ${a} was applied on {d}. Account {l4}.",
    ],
    "fraud_unauthorized": [
        "There are unauthorized transactions of ${a} on my account ending {l4} dated {d}. I did not make these purchases, please investigate.",
        "Someone stole my card details and spent ${a} on {d}. Card {l4} must be blocked and refunded urgently.",
    ],
    "mortgage": [
        "My mortgage servicer misapplied my payment of ${a} on {d} and now reports me late. Loan number ending {l4}.",
        "Escrow shortage notice of ${a} received {d} is incorrect. Mortgage account {l4}, please review.",
    ],
    "loan_servicing": [
        "I paid my personal loan EMI of ${a} on {d} but it still shows overdue. Loan ending {l4}.",
        "The lender keeps calling me about a loan I already closed on {d}. Reference {l4}, amount ${a}.",
    ],
    "account_management": [
        "My savings account ending {l4} was frozen on {d} without explanation, ${a} is inaccessible.",
        "Branch refused to update my address and a service charge of ${a} was deducted on {d}. Account {l4}.",
    ],
}
CLOSERS = ["This is unacceptable.", "I have called three times with no resolution.",
           "Please respond within 7 days.", "I will escalate to the regulator."]


def make_complaints(n=8000, seed=SEED):
    rng = np.random.default_rng(seed + 2)
    labels = list(COMPLAINT_TEMPLATES)
    rows = []
    for i in range(n):
        lab = labels[rng.integers(len(labels))]
        t = COMPLAINT_TEMPLATES[lab][rng.integers(2)]
        d = (pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(rng.integers(0, 365)))).strftime("%d/%m/%Y")
        txt = t.format(a=f"{int(rng.integers(20, 5000)):,}.{int(rng.integers(0, 99)):02d}",
                       l4=int(rng.integers(1000, 9999)), d=d)
        if rng.random() < 0.2:  # cross-topic noise
            other = COMPLAINT_TEMPLATES[labels[rng.integers(len(labels))]][0].split(" ")[:7]
            txt = " ".join(other) + " ... " + txt
        if rng.random() < 0.3:
            txt += " " + CLOSERS[rng.integers(len(CLOSERS))]
        rows.append((i + 1, txt, lab))
    return pd.DataFrame(rows, columns=["complaint_id", "text", "category"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transactions", type=int, default=60000)
    ap.add_argument("--loans", type=int, default=15000)
    ap.add_argument("--complaints", type=int, default=8000)
    a = ap.parse_args()
    make_transactions(a.transactions).to_csv(DATA_DIR / "transactions.csv", index=False)
    make_loans(a.loans).to_csv(DATA_DIR / "loans.csv", index=False)
    make_complaints(a.complaints).to_csv(DATA_DIR / "complaints.csv", index=False)
    print(f"Wrote datasets to {DATA_DIR}")


if __name__ == "__main__":
    main()
