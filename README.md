# Part 4 — FastAPI Churn Scoring Service

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run the API

```bash
uvicorn app.main:app --reload
```

API will be available at: http://localhost:8000  
Interactive docs at: http://localhost:8000/docs

## Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Health check |
| POST | /predict | Single customer churn prediction |
| POST | /batch_predict | Multiple customers churn prediction |

## Sample Request — /predict

```json
{
  "customer_id": "CUST00001",
  "recency_days": 45,
  "frequency_180d": 2,
  "monetary_180d": 1200.0,
  "sessions_30d": 5,
  "last_visit_days_ago": 10,
  "ticket_count_90d": 1,
  "loyalty_tier": "Silver",
  "acquisition_channel": "Organic",
  "city_tier": "Tier 1",
  "age_group": "25-34",
  "preferred_category": "Skin Care",
  "marketing_consent": "Yes",
  "return_rate_180d": 0.0,
  "avg_discount_pct_180d": 0.1,
  "avg_rating_180d": 4.0,
  "category_diversity_180d": 2,
  "negative_ticket_rate_90d": 0.0,
  "avg_resolution_hours_90d": 0.0,
  "days_since_signup": 200,
  "product_views_30d": 8,
  "cart_adds_30d": 2,
  "wishlist_adds_30d": 1,
  "abandoned_carts_30d": 0,
  "email_opens_30d": 3,
  "campaign_clicks_30d": 1
}
```

## Sample Response

```json
{
  "customer_id": "CUST00001",
  "churn_probability": 0.3821,
  "predicted_class": 0,
  "risk_explanation": "LOW RISK — churn probability 38.2%."
}
```

## Run Tests

```bash
python tests/test_api.py
```

## Outputs

- `app/main.py` — FastAPI application
- `tests/test_api.py` — 4 test cases
- `model.pkl` — saved XGBoost model
- `monitoring_plan.md` — post-deployment monitoring plan