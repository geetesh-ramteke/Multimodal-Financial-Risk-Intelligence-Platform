CREATE TABLE IF NOT EXISTS transactions (
    transaction_id BIGINT PRIMARY KEY, customer_id INT, timestamp TIMESTAMP, amount NUMERIC(14,2),
    merchant_category TEXT, channel TEXT, device_type TEXT, is_foreign INT, balance_before NUMERIC(14,2),
    description TEXT, is_fraud INT);
CREATE TABLE IF NOT EXISTS loans (
    loan_id BIGINT PRIMARY KEY, age INT, annual_income NUMERIC, loan_amount NUMERIC, term_months INT,
    credit_score NUMERIC, dti NUMERIC, employment_years NUMERIC, num_delinquencies INT, purpose TEXT,
    loan_notes TEXT, "default" INT);
CREATE TABLE IF NOT EXISTS complaints (complaint_id BIGINT PRIMARY KEY, text TEXT, category TEXT);
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY, created_at TIMESTAMP DEFAULT NOW(), task TEXT NOT NULL, score DOUBLE PRECISION,
    label TEXT, request JSONB, explanation JSONB);
CREATE INDEX IF NOT EXISTS idx_pred_task_time ON predictions(task, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_txn_customer_ts ON transactions(customer_id, timestamp);
