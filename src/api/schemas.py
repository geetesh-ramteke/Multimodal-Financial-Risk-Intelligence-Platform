from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class FraudRequest(BaseModel):
    timestamp: datetime
    amount: float = Field(gt=0, allow_inf_nan=False)
    merchant_category: str = Field(min_length=1, max_length=64)
    channel: str = Field(min_length=1, max_length=32)
    device_type: str = Field(min_length=1, max_length=32)
    is_foreign: int = Field(ge=0, le=1)
    balance_before: float = Field(ge=0, allow_inf_nan=False)
    description: str = Field(max_length=2000)
    # customer behavioural history (from feature store / DB)
    cust_avg_amount: float = Field(default=100.0, ge=0, allow_inf_nan=False)
    cust_std_amount: float = Field(default=50.0, ge=0, allow_inf_nan=False)
    txn_count_24h: int = Field(default=0, ge=0)
    hours_since_last_txn: float = Field(default=24.0, ge=0, allow_inf_nan=False)


class CreditRequest(BaseModel):
    age: int = Field(ge=18, le=100)
    annual_income: float = Field(gt=0, allow_inf_nan=False)
    loan_amount: float = Field(gt=0, allow_inf_nan=False)
    term_months: int = Field(gt=0, le=600)
    credit_score: float = Field(ge=300, le=850, allow_inf_nan=False)
    dti: float = Field(ge=0, le=1.5, allow_inf_nan=False)
    employment_years: float = Field(ge=0, le=80, allow_inf_nan=False)
    num_delinquencies: int = Field(ge=0, le=100)
    purpose: str = Field(min_length=1, max_length=64)
    loan_notes: str = Field(default="", max_length=4000)


class TextRequest(BaseModel):
    text: str = Field(min_length=3, max_length=10000)


class Factor(BaseModel):
    feature: str
    value: float
    shap: float
    direction: str
    text_terms: Optional[List[str]] = None


class RiskResponse(BaseModel):
    score: float
    threshold: float
    decision: str
    risk_tier: str
    model: str
    base_value: float
    top_factors: List[Factor]


class ComplaintResponse(BaseModel):
    category: str
    confidence: float
    probabilities: Dict[str, float]
    analysis: dict
