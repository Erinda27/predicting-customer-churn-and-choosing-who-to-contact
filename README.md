# Predicting Customer Churn and Choosing Who to Contact

**Author:** Erinda Simakaj · **GitHub:** [@Erinda27](https://github.com/Erinda27)

🚀 **[Live demo →](https://predicting-customer-churn-and-choosing-who-to-contact-bmbjrvrg.streamlit.app)**

[![CI](https://github.com/Erinda27/predicting-customer-churn-and-choosing-who-to-contact/actions/workflows/ci.yml/badge.svg)](https://github.com/Erinda27/predicting-customer-churn-and-choosing-who-to-contact/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![App screenshot showing sidebar sliders, customer input form, churn probability result and recommended action](assets/app_screenshot.png)

Predicts which bank customers are likely to leave, then answers the question that actually matters for the business: **which of them is a retention offer worth making to?**

A false positive wastes the cost of an offer. A false negative loses a customer who could have been saved. Because the two errors cost different amounts, the decision threshold is chosen by **expected monetary value**, not by accuracy or a default 0.5 cut-off.

> **Status: results are from synthetic data.** The code, tests, notebook and app are complete and verified. Every number in this README and in [`reports/decision_memo.md`](reports/decision_memo.md) comes from `reports/results.json`, produced by a run on a **synthetic dataset** with the same schema as the Kaggle file, because the real file was not available when this was built. See [Using the real dataset](#using-the-real-dataset) to regenerate everything on real data.

---

## Churn definition

**Churn means `Exited == 1`: the customer had closed their account or left the bank at the time the dataset snapshot was taken.** The dataset has no explicit observation window, so it is unclear over what period churn was measured. This is discussed under [Limitations](#limitations).

## Business framing

For one customer with churn probability `p`:

```
expected net value of an offer = p × success_rate × customer_value − offer_cost
```

Illustrative assumptions (set in `src/churn/config.py`, adjustable live in the app):

| Assumption | Value | Status |
|---|---|---|
| Retention offer cost per customer contacted | £50 | Illustrative |
| Customer lifetime value saved if retained | £500 | Illustrative |
| Probability the offer keeps a true churner | 30% | Illustrative, untested |

With these numbers an offer only pays off above a churn probability of **£50 / (0.30 × £500) = 33.3%** (the break-even point). The threshold is a function of costs, so the 0.5 default is wrong for this problem. With calibrated probabilities, the optimal threshold should sit at the break-even point, and the validation sweep found **0.335**, which confirms the logic.

## Approach

1. **Clean** with deterministic, pure functions (`data.py`). Every change goes into a cleaning log. Rows are only dropped for a duplicate `CustomerId` or an invalid target, and both are logged. Implausible values become missing and are imputed inside the pipeline. Identifiers (`RowNumber`, `CustomerId`, `Surname`) are dropped.
2. **Split** 60/20/20 train/validation/test, stratified on churn, **before** anything is fitted.
3. **Preprocess** (median imputation, scaling, one-hot encoding with `handle_unknown="ignore"`) inside a scikit-learn `Pipeline` / `ColumnTransformer`, fitted on training rows only.
4. **Baseline:** logistic regression with `class_weight="balanced"`.
5. **Boosted model:** LightGBM, or scikit-learn's `HistGradientBoostingClassifier` when LightGBM cannot load. Tuned with 20-candidate `RandomizedSearchCV`, 5-fold stratified CV, scored on **PR-AUC** (average precision).
6. **Calibration:** sigmoid (Platt) calibration fitted by internal CV on the training set. It is kept only if it improves the Brier score on validation. Expected-value decisions need probabilities that mean what they say.
7. **Threshold:** swept from 0 to 1 on the **validation** set and chosen to maximise total expected value. Ties go to the higher threshold (same value, fewer contacts).
8. **Test set:** scored **once**, at the end, with everything already fixed.
9. **Explain** (SHAP TreeExplainer and permutation importance), run **error analysis** by segment, and check a **gender-free** model.

### Leakage risks and how they were avoided

| Risk | Control |
|---|---|
| Preprocessing statistics computed on all data | All transformers live in the pipeline and are fitted on training data only (a unit test checks the scaler and imputer statistics) |
| Identifiers memorised by the model | `RowNumber`, `CustomerId`, `Surname` dropped in cleaning |
| Threshold or calibration tuned on the test set | Calibration uses training-set CV; threshold uses validation; test is scored once |
| Hyperparameters tuned on validation or test | CV search uses the training split only |
| Duplicate customers across splits | Duplicate `CustomerId` rows removed before splitting; a test checks there is no row overlap |

## Results

All figures come from `python -m churn.train --synthetic` (seed 42). The notebook calls the same code and reproduces them exactly. **Synthetic data: 10,000 rows, churn rate 19.9%, split 6,000 / 2,000 / 2,000.**

The boosted model ran on the **HistGradientBoosting fallback**, because LightGBM's macOS wheel could not load without the OpenMP runtime (`libomp`) on the build machine. On Linux, or on macOS after `brew install libomp`, the same code uses LightGBM automatically.

**Model comparison (validation set, 2,000 customers, probabilities cut at 0.5):**

| Model | ROC-AUC | PR-AUC | Precision | Recall | Brier | Accuracy (secondary) |
|---|---|---|---|---|---|---|
| Majority-class baseline | 0.500 | 0.198 | 0.000 | 0.000 | 0.159 | **0.802** |
| Logistic regression (balanced) | 0.686 | 0.347 | 0.304 | 0.632 | 0.221 | 0.640 |
| Gradient boosting, uncalibrated | 0.707 | 0.371 | 0.545 | 0.060 | 0.145 | 0.804 |
| **Gradient boosting, calibrated (final)** | **0.710** | **0.379** | 0.528 | 0.048 | **0.145** | 0.802 |

The majority-class baseline scores 80% accuracy while finding no churners, which is why accuracy is not the headline metric. Best CV PR-AUC was 0.344. The chosen parameters were `max_iter=400, learning_rate=0.01, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=0.0, class_weight=None`. Calibration improved the validation Brier score only slightly (0.1454 to 0.1450). The tuned model already used no class weighting, so its raw probabilities were close to calibrated.

**Final model on the held-out test set (2,000 customers, 397 churners):**

| Metric | At the expected-value threshold (0.335) | At the default 0.5 |
|---|---|---|
| PR-AUC (no-skill = 0.199) | 0.386 | 0.386 |
| ROC-AUC | 0.699 | 0.699 |
| Precision | 0.469 | 0.583 |
| Recall | 0.229 | 0.053 |
| F1 | 0.308 | 0.097 |

**Decision value on the test set** (realised: each contacted churner is worth 30% × £500, and every contact costs £50):

| Strategy | Contacted | Churners reached | Realised value |
|---|---|---|---|
| Contact nobody | 0 | 0 / 397 | £0 |
| Contact everyone | 2,000 | 397 / 397 | **−£40,450** |
| Default threshold 0.5 | 36 | 21 / 397 | +£1,350 |
| **Expected-value threshold 0.335** | **194** | **91 / 397** | **+£3,950** |

**Sensitivity (validation set, success rate 30%):** the optimal threshold tracks break-even closely. At a £25 offer cost the threshold falls to 0.165 and 1,142 of 2,000 customers qualify. At £100 with £500 customer value, no customer clears the 0.667 break-even point, so the right decision is to contact nobody. With costs held at £50 and £500, moving the success rate from 20% to 40% moves the threshold from 0.505 to 0.250 and expected value from £150 to £8,952. Full grid: `reports/tables/sensitivity_grid.csv`.

**What the model relies on** (SHAP and permutation importance agree): age, activity status, credit score, number of products and being in Germany, then gender and balance. Tenure, estimated salary and credit-card ownership contribute almost nothing. Because the data is synthetic, the true generating process is known (`make_synthetic.py`). The explanation methods recovered it and gave near-zero importance to tenure and salary, which play no part in the generator. This checks that the explanation pipeline works. It says nothing about real customers.

**Key figures** (`reports/figures/`):

| | |
|---|---|
| ![Expected value by threshold](reports/figures/threshold_expected_value.png) | ![Sensitivity heatmaps](reports/figures/sensitivity_heatmaps.png) |
| ![ROC and PR curves](reports/figures/roc_pr_validation.png) | ![SHAP summary](reports/figures/shap_summary.png) |

Also: `calibration_validation.png`, `confusion_test.png`, `permutation_importance.png`, `eda_class_balance.png` and `eda_churn_by_segment.png`.

### Error analysis and fairness (validation set, threshold 0.335)

- **Geography.** The model misses 94% of churners in Spain (60 of 64), where the churn rate is lowest (13%). It wrongly flags 18% of German customers who stayed, against 4% in France and 3% in Spain. Germany's higher base rate (31%) lifts everyone's score there, including people who stay.
- **Age.** It misses 95% of churners aged 18 to 30, because their scores rarely reach the threshold. It wrongly flags 59% of stayers aged 61 and over (a small group of 50).
- **Products.** Customers with 2 products have their churn missed most often (85%). Those with 3 products are over-flagged (29% false positive rate, n=70).
- **Gender.** Recall is 29% for women and 19% for men. Women who stay are flagged slightly more often (9% vs 6%).
- **Gender-free model.** Removing gender left PR-AUC unchanged (0.379 to 0.380) and lowered validation expected value by £129 (£2,563 to £2,434). Gender adds almost nothing and could be dropped.

Using gender or location to decide who receives an offer could breach equality or consumer-protection rules in a real lending or retention context, and could be unfair even where it is legal. Any real use needs a legal and ethics review.

## Data

The project expects the Kaggle **Bank Customer Churn** dataset, the common 10,000-row version (file `Churn_Modelling.csv`) with columns `RowNumber, CustomerId, Surname, CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Exited`.

- **Licence:** check the dataset's licence on its Kaggle page before redistributing it. **Raw data is never committed**: `data/raw/`, `data/processed/` and `data/synthetic/` are gitignored.
- **Identifiers** (`RowNumber`, `CustomerId`, `Surname`) are dropped before modelling.

### Using the real dataset

**Option A, Kaggle CLI.** This needs a Kaggle account and an API token in `~/.kaggle/kaggle.json`. Find the dataset page (search Kaggle for "Churn_Modelling.csv". One common upload is `shrutimechlearn/churn-modelling`; check that the slug and the columns match before using it). Then run:

```bash
pip install kaggle
kaggle datasets download -d <owner/dataset-name> -p data/raw --unzip
```

**Option B, manual.** Download the CSV from the dataset page and save it as `data/raw/Churn_Modelling.csv`.

Then regenerate everything:

```bash
python -m churn.train                                                        # model, figures, tables, results.json
jupyter nbconvert --to notebook --execute --inplace notebooks/churn_analysis.ipynb
```

**After that, update every number** in this README's Results section and in `reports/decision_memo.md` from the new `reports/results.json` and `reports/tables/`. Also remove the synthetic-data notices. If the file is missing, `python -m churn.train` stops with a clear error. The notebook falls back to synthetic data and prints a notice.

### Synthetic data

`src/churn/make_synthetic.py` (`python -m churn.make_synthetic`) generates 10,000 rows with the same schema and plausible but **artificial** relationships. Tests, the notebook and the demo all run without the real file. Do not draw conclusions about any real bank from it.

## Repository structure

```
├── README.md
├── LICENSE                     MIT (code only; the dataset has its own licence)
├── requirements.txt            pinned versions
├── pyproject.toml              makes src/churn installable/importable
├── data/
│   ├── raw/                    put Churn_Modelling.csv here (gitignored)
│   └── processed/              (gitignored)
├── notebooks/churn_analysis.ipynb
├── src/churn/
│   ├── config.py               paths, seed, schema, churn definition, business assumptions
│   ├── data.py                 loading, schema validation, cleaning with a log
│   ├── features.py             preprocessing pipeline and stratified split
│   ├── models.py               baseline, boosted model, tuning, calibration, save/load
│   ├── evaluate.py             metrics, segment error analysis, plots
│   ├── business.py             expected value, threshold optimisation, sensitivity
│   ├── explain.py              SHAP and permutation importance
│   ├── train.py                end-to-end training (python -m churn.train)
│   └── make_synthetic.py       synthetic demo data
├── app/streamlit_app.py        interactive risk and decision tool
├── models/churn_model.joblib   demo model trained on SYNTHETIC data
├── reports/
│   ├── decision_memo.md        1-2 page memo for a non-technical reader
│   ├── results.json            every headline number, written by the run
│   ├── tables/                 cleaning log, metrics, CV results, sweeps, segments, importance
│   └── figures/                all plots
└── tests/                      58 pytest tests on synthetic data (no real file needed)
```

## How to run

Requires **Python 3.11 or newer** (verified on Python 3.14 with the pinned versions).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

macOS only: LightGBM needs OpenMP (`brew install libomp`). Without it the code falls back to scikit-learn's HistGradientBoosting automatically.

```bash
pytest                                        # 58 tests, synthetic data only, ~10 s
python -m churn.train --synthetic             # train on demo data (~2 min)
python -m churn.train                         # train on data/raw/Churn_Modelling.csv
jupyter nbconvert --to notebook --execute --inplace notebooks/churn_analysis.ipynb
streamlit run app/streamlit_app.py
```

The app shows churn probability, a risk band, the expected value of an offer and a recommended action. It also gives a SHAP explanation of the prediction. Sidebar sliders change the offer cost, customer value and success rate. When they differ from the training assumptions, the app switches from the saved threshold to the break-even probability for the new costs. If no model is found, it tells you how to train one.

### Deploying the app

**Streamlit Community Cloud** (free) is the natural host:

1. Sign in at share.streamlit.io with GitHub and grant access to this repository (private repositories are supported).
2. Click *Create app*, pick the repository and branch `main`, and set the main file to `app/streamlit_app.py`.
3. Under *Advanced settings*, choose Python 3.12. Deploy. The synthetic demo model is committed, so no training step is needed.

**Vercel is not a good fit.** Streamlit needs a long-running Python server with websockets, and Vercel runs serverless functions. Use Streamlit Community Cloud, Hugging Face Spaces, Render or a container host instead.

## Limitations

- **Results are from synthetic data.** They show the method works. They do not describe any real bank.
- **Data provenance and age.** The public Kaggle dataset is widely used for teaching. Its source is unclear and it may itself be synthetic or heavily processed.
- **No time dimension.** It is a single snapshot. We cannot see when customers left or model behaviour over time.
- **Unclear churn window.** `Exited` does not state the period over which churn was measured.
- **Possible bias.** Error rates differ sharply by geography and age (see above). Gender and geography should not drive offers without legal and ethical review.
- **No intervention data.** The 30% success rate and the £50 and £500 figures are assumptions. The threshold and value estimates are only as good as those inputs, which is why the sensitivity analysis is included. Realised value on the test set also assumes the 30% success rate.
- **Distribution shift.** Changes in behaviour, pricing or competition will degrade the model and its calibration. It needs monitoring and periodic recalibration.
- **Association, not causation.** SHAP and permutation importance describe what the model relies on. Only an experiment can show that an action reduces churn.
- **Before real use:** retrain on the bank's own data, then run an A/B test with a randomised holdout to measure the real offer success rate. Monitor calibration and contact volumes.

## Design decisions

- **Why PR-AUC and not accuracy?** Only about 20% of customers churn. A model that flags nobody scores 80% accuracy and is useless (see the majority-class row). PR-AUC measures how well the model ranks the rare class. The decision itself is then judged in money.
- **How were imbalance and leakage handled?** The split is stratified 60/20/20 and made before any fitting. All preprocessing sits in a pipeline fitted on training rows only, and identifiers are dropped. Hyperparameters were tuned by CV on training data, the threshold on validation, and the test set was scored once. For imbalance, class weights were part of the search (CV preferred none here), PR-AUC was the scoring metric, and the cost-based threshold was tuned rather than relying on 0.5. Probabilities were calibrated because the expected-value rule needs them to be accurate, not only well ranked.
- **Why does the threshold depend on business costs?** Contacting a customer pays when `p × success × value > cost`, so the cut-off is `cost / (success × value)`. Change the costs and the threshold moves: 0.165 at a £25 offer, 0.335 at £50, and no one at £100. The optimum found on data (0.335) matched the theoretical break-even (0.333), which shows the probabilities are well calibrated. The 0.5 default ignores the economics and left £2,600 on the table in the test set (£1,350 against £3,950).
- **What does the model get wrong, and why?** It misses almost all churners who look low-risk on the available features: young customers, Spanish customers and those with 2 products. It over-flags stayers in high-base-rate groups (Germany, over-60s, 3 products) because group membership raises everyone's score. Segment analysis finds these problems. The headline score hides them.
- **What would you do next?** Retrain on real data and run a randomised pilot to measure the true offer success rate. Then review fairness before using location or gender, and add drift and calibration monitoring.

## Dependencies

Pinned in `requirements.txt`: numpy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0, lightgbm 4.7.0, shap 0.53.0, matplotlib 3.10.8, seaborn 0.13.2, joblib 1.5.3, threadpoolctl 3.7.0, streamlit 1.65.0, pytest 9.1.1, and Jupyter tooling (jupyter 1.1.1, nbconvert 7.17.2, nbformat 5.11.1, ipykernel 7.4.0) for running the notebook.

## Licence

- **Code:** MIT. See [`LICENSE`](LICENSE).
- **Dataset:** not included. It is governed by its own licence on Kaggle, so check it before redistributing.
- **Demo model** (`models/churn_model.joblib`): trained on synthetic data only, so it contains no real customer information. Never commit a model trained on real customer data.
