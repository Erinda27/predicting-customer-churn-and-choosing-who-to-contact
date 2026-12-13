# Model Card — Customer Churn Classifier

## Model details

| Field | Value |
|---|---|
| Model type | HistGradientBoostingClassifier (scikit-learn) with Platt/sigmoid calibration |
| Task | Binary classification — will this bank customer churn? |
| Output | Calibrated probability ∈ [0, 1] |
| Decision threshold | 0.335 (expected-value optimised, not accuracy-optimised) |
| Framework | scikit-learn 1.8 |
| Author | Erinda Simakaj |
| Date | 2024 |
| Licence | MIT (code); Kaggle Bank Customer Churn Dataset (data, non-commercial) |

---

## Intended use

**What this is for:**
- Portfolio demonstration of cost-sensitive churn modelling
- Illustrating how to frame a retention decision as an expected-value problem, not an accuracy problem
- Providing an interactive what-if tool for business stakeholders to explore threshold sensitivity

**What this is NOT for:**
- Making decisions about real bank customers
- Any production deployment without retraining on real, recent, representative data
- Jurisdictions where automated profiling of financial customers requires regulatory approval

---

## Training data

| Field | Value |
|---|---|
| Source | Synthetic dataset generated from the structure of the Kaggle Bank Customer Churn Dataset |
| Rows | 10,000 |
| Churn rate | 19.9% |
| Split | 60% train / 20% validation / 20% test |
| Real customer data used | No — synthetic only |
| Data licence | Public (Kaggle) |

The raw Kaggle CSV is **gitignored**. Only the synthetic fallback (`data/synthetic/churn_synthetic.csv`) is committed.

---

## Features

| Feature | Type | Note |
|---|---|---|
| CreditScore | Numeric | 300–850 |
| Geography | Categorical | France / Germany / Spain |
| Gender | Categorical | Included but see fairness section |
| Age | Numeric | 18–92 |
| Tenure | Numeric | 0–10 years |
| Balance | Numeric | Account balance (£) |
| NumOfProducts | Numeric | 1–4 |
| HasCrCard | Binary | |
| IsActiveMember | Binary | |
| EstimatedSalary | Numeric | |

---

## Performance (test set, n = 2,000)

Primary metric is **PR-AUC**, not accuracy. Accuracy is a misleading metric here because 80% of customers do not churn — a model that predicts "nobody churns" scores 80% accuracy.

| Metric | Value |
|---|---|
| PR-AUC | 0.386 |
| ROC-AUC | 0.699 |
| Brier score | 0.145 |
| Baseline PR-AUC (majority class) | 0.199 |

**At the business threshold (0.335):**

| Metric | Value |
|---|---|
| Precision | 0.47 |
| Recall | 0.23 |
| Expected value (vs contact-nobody) | +£3,950 on 2,000 customers |

---

## Top features (SHAP)

| Rank | Feature | Direction |
|---|---|---|
| 1 | Age | Higher age → higher churn risk |
| 2 | IsActiveMember | Inactive → higher churn risk |
| 3 | CreditScore | Lower score → higher churn risk |
| 4 | NumOfProducts | Non-linear (1 or 4 products → higher risk) |
| 5 | Geography_Germany | Germany → higher churn risk |

---

## Fairness

A gender-free model (Gender excluded) produces a marginally **higher** PR-AUC (0.380 vs 0.379) and similar expected value at the same threshold. Gender is therefore not a useful predictor and would be removed before any real deployment.

The interactive app lets users set custom economic assumptions (offer cost, customer value, success rate) to explore how the threshold changes.

---

## Limitations

- Trained on synthetic data: results may not generalise to any real bank's customer base
- Churn definition is binary (left / stayed); it does not capture partial churn (reduced activity, balance withdrawal)
- No temporal features: the model does not know the recency of customer activity changes
- 23% recall at the recommended threshold: the model correctly flags only about 1 in 4 churners — this is an economic constraint, not a modelling failure (most churners do not look costly enough to contact at £50 per offer)
- No data drift monitoring: performance should be tracked over time if deployed

---

## Ethical considerations

- This model scores individual customers. Any real deployment must comply with GDPR Article 22 (automated individual decision-making) and relevant financial regulation (FCA in the UK)
- The recommended threshold was set by expected-value analysis assuming £50 offer cost, £500 customer value, 30% success rate — these are **illustrative placeholders**, not measured facts
- Do not use this model to decide whether to offer or deny a financial product
