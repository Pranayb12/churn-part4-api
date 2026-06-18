from fastapi.testclient import TestClient
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
sys.path.insert(0, '.')
from app.main import app

client = TestClient(app)

# Test 1 — Health check
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    print("✅ Test 1 passed — /health")

# Test 2 — Single predict low risk customer
def test_predict_low_risk():
    payload = {
        "customer_id": "CUST_TEST_001",
        "recency_days": 5,
        "frequency_180d": 5,
        "monetary_180d": 3000.0,
        "sessions_30d": 10,
        "last_visit_days_ago": 2,
        "ticket_count_90d": 0,
        "loyalty_tier": "Platinum",
        "acquisition_channel": "Organic",
        "city_tier": "Tier 1",
        "age_group": "25-34",
        "preferred_category": "Skin Care",
        "marketing_consent": "Yes",
        "return_rate_180d": 0.0,
        "avg_discount_pct_180d": 0.1,
        "avg_rating_180d": 4.5,
        "category_diversity_180d": 3,
        "negative_ticket_rate_90d": 0.0,
        "avg_resolution_hours_90d": 0.0,
        "days_since_signup": 365,
        "product_views_30d": 15,
        "cart_adds_30d": 3,
        "wishlist_adds_30d": 2,
        "abandoned_carts_30d": 0,
        "email_opens_30d": 5,
        "campaign_clicks_30d": 2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "churn_probability" in data
    assert data["predicted_class"] in [0, 1]
    print(f"✅ Test 2 passed — /predict | proba: {data['churn_probability']}")

# Test 3 — Single predict high risk customer
def test_predict_high_risk():
    payload = {
        "customer_id": "CUST_TEST_002",
        "recency_days": 200,
        "frequency_180d": 0,
        "monetary_180d": 0.0,
        "sessions_30d": 0,
        "last_visit_days_ago": 45,
        "ticket_count_90d": 3,
        "loyalty_tier": "Not Enrolled",
        "acquisition_channel": "Google Search",
        "city_tier": "Tier 3",
        "age_group": "45+",
        "preferred_category": "Makeup",
        "marketing_consent": "No",
        "return_rate_180d": 0.5,
        "avg_discount_pct_180d": 0.4,
        "avg_rating_180d": 2.0,
        "category_diversity_180d": 1,
        "negative_ticket_rate_90d": 0.8,
        "avg_resolution_hours_90d": 48.0,
        "days_since_signup": 60,
        "product_views_30d": 0,
        "cart_adds_30d": 0,
        "wishlist_adds_30d": 0,
        "abandoned_carts_30d": 0,
        "email_opens_30d": 0,
        "campaign_clicks_30d": 0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] == 1
    print(f"✅ Test 3 passed — /predict high risk | proba: {data['churn_probability']}")

# Test 4 — Batch predict
def test_batch_predict():
    customers = [
        {
            "customer_id": f"CUST_BATCH_{i:03d}",
            "recency_days": 30 + i*10,
            "frequency_180d": max(0, 3-i),
            "monetary_180d": 1000.0,
            "sessions_30d": 5,
            "last_visit_days_ago": 5,
            "ticket_count_90d": 0,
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
        for i in range(3)
    ]
    response = client.post("/batch_predict", json=customers)
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 3
    print(f"✅ Test 4 passed — /batch_predict | {data['total']} predictions returned")

if __name__ == "__main__":
    test_health()
    test_predict_low_risk()
    test_predict_high_risk()
    test_batch_predict()
    print("\n✅ All tests passed!")