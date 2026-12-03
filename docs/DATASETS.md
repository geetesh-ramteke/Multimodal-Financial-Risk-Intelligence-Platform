# Dataset integration guide

The repository's default data generator writes three files to `data/raw/`:

- `transactions.csv` — generated transaction records and `is_fraud` target.
- `loans.csv` — generated applicant/loan records and `default` target.
- `complaints.csv` — generated complaint `text` and `category` target.

The training modules currently expect the project's internal schema. Public datasets need explicit adapters before training.

## Suggested source mapping

| Task | Public source | Required work before use |
|---|---|---|
| Fraud | PaySim | Map transaction type, amount, balances, timestamp/customer key, description/text field if available, and fraud target. PaySim does not provide the same rich narrative text as the synthetic generator; do not fabricate text and call it observed data. |
| Fraud | ULB Credit Card Fraud | Map anonymized PCA components, amount, time, and class label. This source has no native customer narrative text; use it for a structured-only benchmark unless a separately sourced, properly linked text field exists. |
| Credit | Home Credit Default Risk | Define the prediction target and application-time feature set. Join auxiliary tables only with documented keys and ensure all features are available at application time. The source does not provide free-form loan notes equivalent to the synthetic schema. |
| Complaints | CFPB | Map complaint narrative to `text` and a documented issue/product taxonomy to `category`. Deduplicate and use temporal or group-aware splits where appropriate. |

## Rules for defensible evaluation

1. Keep separate train/validation/test partitions for each source and task.
2. Use time-based splits when the data has a meaningful timestamp; otherwise document the split design.
3. Prevent customer/account overlap across splits where repeated entities can leak behavior.
4. Fit imputers, encoders, vectorizers, SVD/PCA, feature selection, and resampling only on training data.
5. Never use post-outcome fields, investigation outcomes, company responses, or future payment information as predictors for an earlier decision.
6. Compare structured-only, text-only (where applicable), and fused models on the same held-out population.
7. Report class prevalence, confusion matrix, PR-AUC, precision, recall, F1, threshold selection, calibration, and uncertainty where appropriate.
8. Record dataset URL, access date, license/terms, version, filtering, and preprocessing decisions.

## No false joins

The public datasets listed in the README do not share a universal customer identifier. Do not join them by row number, name similarity, or arbitrary IDs. If a unified demo is needed, generate a separate synthetic linked dataset and label it as synthetic. Keep real public datasets as independent task-specific evaluations unless a valid linkage is explicitly supplied.
