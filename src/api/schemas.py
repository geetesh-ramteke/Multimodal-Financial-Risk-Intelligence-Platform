from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class FraudRequest(BaseModel):
    timestamp: datetime
    amount: float = Field(gt=0)
    merchant_category: str
    channel: str
    device_type: str
    is_foreign: int = Field(ge=0, le=1)
    balance_before: float = Field(ge=0)
    description: str
    # customer behavioural history (from feature store / DB)
    cust_avg_amount: float = 100.0
    cust_std_amount: float = 50.0
    txn_count_24h: int = 0
    hours_since_last_txn: float = 24.0


class CreditRequest(BaseModel):
    age: int = Field(ge=18, le=100)
    annual_income: float = Field(gt=0)
    loan_amount: float = Field(gt=0)
    term_months: int = Field(gt=0)
    credit_score: float = Field(ge=300, le=850)
    dti: float = Field(ge=0, le=1.5)
    employment_years: float = Field(ge=0)
    num_delinquencies: int = Field(ge=0)
    purpose: str
    loan_notes: str = ""


class TextRequest(BaseModel):
    text: str = Field(min_length=3)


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
