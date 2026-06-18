from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import pickle
import pandas as pd
import numpy as np

# ── Load model ──────────────────────────────────────────────────
with open('model.pkl', 'rb') as f:
    artifact = pickle.load(f)

model        = artifact['model']
FEATURE_COLS = artifact['feature_cols']
THRESHOLD    = artifact['threshold']

app = FastAPI(
    title="Churn Scoring API",
    description="D2C Customer Churn Prediction Service",
    version="1.0.0"
)

# ── Input Schema ─────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    customer_id:              str
    city_tier:                str = Field(default="Tier 1")
    age_group:                str = Field(default="25-34")
    acquisition_channel:      str = Field(default="Organic")
    loyalty_tier:             str = Field(default="Not Enrolled")
    preferred_category:       str = Field(default="Skin Care")
    marketing_consent:        str = Field(default="Yes")
    recency_days:             int = Field(default=30)
    frequency_180d:           int = Field(default=2)
    monetary_180d:            float = Field(default=1000.0)
    return_rate_180d:         float = Field(default=0.0)
    avg_discount_pct_180d:    float = Field(default=0.1)
    avg_rating_180d:          float = Field(default=4.0)
    category_diversity_180d:  int = Field(default=1)
    ticket_count_90d:         int = Field(default=0)
    negative_ticket_rate_90d: float = Field(default=0.0)
    avg_resolution_hours_90d: float = Field(default=0.0)
    days_since_signup:        int = Field(default=180)
    sessions_30d:             int = Field(default=5)
    product_views_30d:        int = Field(default=10)
    cart_adds_30d:            int = Field(default=2)
    wishlist_adds_30d:        int = Field(default=1)
    abandoned_carts_30d:      int = Field(default=0)
    email_opens_30d:          int = Field(default=3)
    campaign_clicks_30d:      int = Field(default=1)
    last_visit_days_ago:      int = Field(default=5)

# ── Helper ───────────────────────────────────────────────────────
def prepare_features(customer: CustomerFeatures) -> pd.DataFrame:
    data = customer.dict()
    data.pop('customer_id')
    df = pd.DataFrame([data])

    # One-hot encode categoricals
    cat_cols = ['city_tier','age_group','acquisition_channel',
                'loyalty_tier','preferred_category','marketing_consent']
    df = pd.get_dummies(df, columns=cat_cols)

    # Align to training feature columns
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0
    df = df[FEATURE_COLS]
    return df

def get_risk_explanation(proba: float, recency: int, sessions: int, tickets: int) -> str:
    reasons = []
    if recency > 90:
        reasons.append("high recency (no recent order)")
    if sessions < 3:
        reasons.append("low web engagement")
    if tickets >= 2:
        reasons.append("multiple support tickets")
    if proba >= 0.7:
        risk = "HIGH RISK"
    elif proba >= 0.4:
        risk = "MEDIUM RISK"
    else:
        risk = "LOW RISK"
    explanation = f"{risk} — churn probability {proba:.1%}."
    if reasons:
        explanation += f" Key signals: {', '.join(reasons)}."
    return explanation

# ── Endpoints ────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "XGBoost",
        "threshold": THRESHOLD,
        "features": len(FEATURE_COLS)
    }

@app.post("/predict")
def predict(customer: CustomerFeatures):
    try:
        df = prepare_features(customer)
        proba = float(model.predict_proba(df)[0][1])
        pred  = int(proba >= THRESHOLD)
        explanation = get_risk_explanation(
            proba,
            customer.recency_days,
            customer.sessions_30d,
            customer.ticket_count_90d
        )
        return {
            "customer_id":   customer.customer_id,
            "churn_probability": round(proba, 4),
            "predicted_class":   pred,
            "risk_explanation":  explanation
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/batch_predict")
def batch_predict(customers: List[CustomerFeatures]):
    if len(customers) > 500:
        raise HTTPException(status_code=400, detail="Max 500 customers per batch")
    results = []
    for customer in customers:
        try:
            df = prepare_features(customer)
            proba = float(model.predict_proba(df)[0][1])
            pred  = int(proba >= THRESHOLD)
            explanation = get_risk_explanation(
                proba,
                customer.recency_days,
                customer.sessions_30d,
                customer.ticket_count_90d
            )
            results.append({
                "customer_id":       customer.customer_id,
                "churn_probability": round(proba, 4),
                "predicted_class":   pred,
                "risk_explanation":  explanation
            })
        except Exception as e:
            results.append({
                "customer_id": customer.customer_id,
                "error": str(e)
            })
    return {"predictions": results, "total": len(results)}