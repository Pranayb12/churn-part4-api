# Monitoring Plan
## D2C Churn Scoring API — Post Deployment

---

## 1. Data Drift Monitoring

| Feature | Check | Frequency | Alert Threshold |
|---|---|---|---|
| recency_days | Mean drift | Weekly | ±15 days from baseline |
| sessions_30d | Mean drift | Weekly | ±2 sessions from baseline |
| monetary_180d | Mean drift | Monthly | ±20% from baseline |
| loyalty_tier | Distribution shift | Monthly | >5% category change |

**Tool:** Log all incoming /predict payloads to a database.
Compute weekly feature distributions and compare to training data.

---

## 2. Prediction Distribution Monitoring

| Metric | Baseline | Alert Threshold |
|---|---|---|
| Mean churn probability | ~0.47 | Outside 0.35 - 0.60 |
| % predicted as churn | ~47% | Outside 35% - 60% |
| High risk (proba > 0.7) | Monitor weekly | >30% spike |

If mean predicted probability shifts significantly, the model
may be seeing out-of-distribution customers.

---

## 3. Business Outcome Tracking

| Metric | How to Measure | Frequency |
|---|---|---|
| Actual churn rate | Compare predictions vs actual purchases 60 days later | Monthly |
| Retention campaign ROI | Revenue recovered / campaign cost | Monthly |
| False negative rate | Churners who were scored low risk | Monthly |
| Precision on high-risk | Did flagged customers actually churn | Monthly |

---

## 4. API Health Monitoring

| Metric | Alert Threshold |
|---|---|
| Response time | > 500ms average |
| Error rate | > 1% of requests |
| 4xx errors | > 5% of requests |
| Model load failure | Any occurrence |

---

## 5. Retraining Triggers

Retrain the model if any of the following occur:

- ROC-AUC on recent actuals drops below 0.80
- Actual churn rate shifts by more than 5% from training baseline
- Major product launch or pricing change
- More than 90 days since last training
- Feature distribution drift detected in 3+ key features

---

## 6. Responsible Use Policy

### How the API output SHOULD be used:
- Prioritising which customers to contact for retention
- Allocating retention budget across segments
- Triggering automated re-engagement email flows
- Flagging high-risk customers for human review

### How the API output should NOT be used:
- Denying customers access to products or services
- Automatically cancelling accounts based on churn score
- Sharing churn scores externally or with third parties
- Making permanent decisions without human review
- Using as the only input — always combine with human judgment

### Important notes:
- Churn score is a probability estimate, not a certainty
- High-value customers with high churn scores deserve
  personal outreach, not automated discount blasts
- Review model predictions for demographic fairness quarterly
- All predictions should be logged for audit purposes