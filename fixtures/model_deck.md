# Model deck — Give Me Some Credit retail PD

Documentation for **model risk / validation** review. Primary evidence for the Maven Model Risk Analyst agent.  
All metrics and IDs below were pulled from the successful Databricks train job on **2026-10-21** (UTC), not invented.

---

## 1. Model identity & purpose

| Field | Value |
|-------|--------|
| **Model name (UC)** | `llmops_dev.lennon_jcruz.credit_pd_model` |
| **Chosen version (final)** | **1** (only registered version; status `READY`; **no UC aliases** set) |
| **Purpose** | Offline **retail probability of default (PD)** demonstration model on the public Give Me Some Credit dataset |
| **Intended use** | Assessment object for LLMOps / model-risk exercises — **not** for live credit decisions or regulatory capital |
| **Owner** | Lennon Cruz |
| **Algorithm** | sklearn `Pipeline`: `StandardScaler` → `LogisticRegression` (L2, `class_weight=balanced`, `solver=lbfgs`) |
| **Output** | Continuous score `pd_score` ∈ (0,1) ≈ P(`SeriousDlqin2yrs` = 1) |

---

## 2. Environment & ownership

| Field | Value |
|-------|--------|
| Workspace | `https://dbc-88df4c2c-4033.cloud.databricks.com` (org `7474648231747660`) |
| UC catalog / schema | `llmops_dev` / `lennon_jcruz` |
| SQL warehouse (reference) | `f53e7afde0b26c86` |
| Bundle | `credit-pd-gmsc` (Asset Bundle target `dev`) |
| Job name | `[dev lennon_jcruz] credit-pd-train` (`train_credit_pd`) |
| Repo | `credit_model_maven_llmops_demo` |

---

## 3. Lineage — job, MLflow, registered model

| Field | Value |
|-------|--------|
| Job ID | `1020127735412279` |
| Job run ID | `645613648276148` |
| Task run ID (`ingest_and_train`) | `951099310695149` |
| Job run result | **SUCCESS** (terminated successfully) |
| Job run URL | https://dbc-88df4c2c-4033.cloud.databricks.com/jobs/1020127735412279/runs/645613648276148?o=7474648231747660 |
| MLflow experiment path | `/Users/<workspace-user>/llmops/credit_pd` (deployer Workspace home; DAB `${workspace.current_user.userName}`) |
| Experiment ID | `3180285141089424` |
| Experiment artifact root | `dbfs:/databricks/mlflow-tracking/3180285141089424` |
| **MLflow run_id (final)** | **`ec8dd9002c6e4fdf9deaa31180e73e3c`** |
| Run name | `credit-pd-logistic` |
| Run artifact URI | `dbfs:/databricks/mlflow-tracking/3180285141089424/ec8dd9002c6e4fdf9deaa31180e73e3c/artifacts` |
| Registered model | `llmops_dev.lennon_jcruz.credit_pd_model` **version 1** |
| Model source run | same `run_id` above |
| Notebook exit payload | `uc_model=llmops_dev.lennon_jcruz.credit_pd_model`, `holdout_auc≈0.8021`, `holdout_ks≈0.4568`, `run_id=ec8dd9002c6e4fdf9deaa31180e73e3c` |

**Deploy / “champion” choice for this review:** UC model version **1** from run `ec8dd9002c6e4fdf9deaa31180e73e3c`. No `@Champion` / `@Production` alias has been assigned yet.

---

## 4. Data — source, split, UC objects

### Source

| Item | Value |
|------|--------|
| Dataset | [Give Me Some Credit (Kaggle)](https://www.kaggle.com/datasets/brycecf/give-me-some-credit-dataset) |
| File | `cs-training.csv` |
| Volume path | `/Volumes/llmops_dev/lennon_jcruz/credit_pd_data/cs-training.csv` |
| Volume (UC) | `llmops_dev.lennon_jcruz.credit_pd_data` |
| Ingest | Job downloads via kagglehub when missing (Databricks secret `lennon_kaggle` / `api_token` → `KAGGLE_API_TOKEN`) |

### Target

`SeriousDlqin2yrs` — binary; 1 = serious delinquency / 90+ DPD experience within 2 years (contest label definition).

### Split & row counts (from UC tables after the successful run)

| Object | UC name | Rows |
|--------|---------|-----:|
| Raw | `llmops_dev.lennon_jcruz.credit_pd_raw` | **150,000** |
| Train | `llmops_dev.lennon_jcruz.credit_pd_train` | **120,000** |
| Holdout | `llmops_dev.lennon_jcruz.credit_pd_holdout` | **30,000** |
| Metrics | `llmops_dev.lennon_jcruz.credit_pd_metrics` | 2 rows (train + holdout) |

| Split control | Value |
|---------------|--------|
| Holdout fraction | 0.2 (stratified on target) |
| Random seed | 42 |
| Train / holdout | 80% / 20% |

Train and holdout tables include scored column `pd_score` plus the ten features and target.

---

## 5. Features & preprocessing

### Features (10 — no engineered interactions)

1. `RevolvingUtilizationOfUnsecuredLines`
2. `age`
3. `NumberOfTime30-59DaysPastDueNotWorse`
4. `DebtRatio`
5. `MonthlyIncome`
6. `NumberOfOpenCreditLinesAndLoans`
7. `NumberOfTimes90DaysLate`
8. `NumberRealEstateLoansOrLines`
9. `NumberOfTime60-89DaysPastDueNotWorse`
10. `NumberOfDependents`

### Preprocessing

1. Drop anonymous index column if present (`Unnamed: 0`).
2. Stratified train/holdout split on `SeriousDlqin2yrs`.
3. **Median imputation** of features — medians **fit on train only**, applied to holdout.
4. `StandardScaler` fit on train features inside the sklearn pipeline; coefficients are in **scaled** space (see MLflow artifact `model_artifacts.json`).

---

## 6. Algorithm & hyperparameters

| Parameter | Value |
|-----------|--------|
| Algorithm | `logistic_regression` |
| Pipeline | `StandardScaler` → `LogisticRegression` |
| `C` | 1.0 |
| `max_iter` | 1000 |
| `class_weight` | `balanced` |
| `solver` | `lbfgs` (sklearn default for this setup) |
| `n_features` | 10 |

Hyperparameters are deliberately simple (interpretability / demo over leaderboard chase).

---

## 7. Performance metrics (actual — from `credit_pd_metrics` / MLflow)

Source: `llmops_dev.lennon_jcruz.credit_pd_metrics` (`trained_at` = `2026-10-21T15:01:41.704Z`) and MLflow run `ec8dd9002c6e4fdf9deaa31180e73e3c`.

| Split | N | Default rate | AUC | KS |
|-------|--:|-------------:|----:|---:|
| **Train** | 120,000 | 0.06684 | **0.7900** | **0.4295** |
| **Holdout** | 30,000 | 0.06683 | **0.8021** | **0.4568** |

Full precision (as stored):

| Split | AUC | KS | Default rate |
|-------|-----|-----|--------------|
| Train | 0.7899751035189011 | 0.4294893589785693 | 0.06684166666666666 |
| Holdout | 0.8021461794700605 | 0.45683487298898673 | 0.06683333333333333 |

**KS definition:** \(\max |TPR - FPR|\) along the ROC curve.

**Discrimination:** Holdout AUC ≈ 0.80 and KS ≈ 0.46 are in a plausible ballpark for a simple logit on GMSC (not GBDT-competitive).

**Soft spot for reviewers:** Holdout AUC/KS are **slightly higher** than train (0.802 vs 0.790 AUC). With a large N and stratified split this can occur from sampling noise / regularization + class weighting, but there is **no separate OOT or through-time validation** to confirm stability. Treat as a validation follow-up, not as proof of superiority on unseen time periods.

Local `scripts/smoke_train.py` uses **synthetic** data only — those numbers are **not** evidence for this deck.

---

## 8. Intended use & out of scope

**In scope**

- Offline PD scores for LLMOps / model-risk review.
- Inputs: the ten features above, imputed with **training** medians, then scored by the registered pipeline.
- Output: `pd_score` ≈ P(default label).

**Out of scope**

- Scorecard WOE binning, reject inference, cut-off policy, calibration for pricing.
- Fairness / adverse-impact testing, challenger models, economic capital.
- Production decisioning or regulatory IRB/PD model approval.

---

## 9. Limitations, monitoring expectations, known gaps

### Limitations (honest)

- **Public contest data**, not a bank book; population and label definitions differ from production portfolios.
- **Random holdout only** — no time-based or vintage OOT validation; risk of optimistic generalization vs. true through-time performance.
- **Linear logit** on scaled raw features; GMSC has heavy tails and capped delinquency counts — gradient-boosted trees would typically beat AUC.
- **Missingness** via medians only; `MonthlyIncome` / `NumberOfDependents` missingness may be informative and is not modeled as such.
- **Class imbalance** handled with `class_weight=balanced`; threshold selection and probability calibration are not addressed.
- **No fairness, stability, or challenger analysis** in this package.
- **No UC model alias** (`Champion` / `Production`) — version pinning for “deploy” is by explicit version **1** / run_id above.
- **Not a regulatory capital model** and not approved for credit decisions.

### Monitoring expectations (suggested for later)

- Track holdout (or OOT) AUC / KS vs. this baseline (holdout AUC **0.8021**, KS **0.4568**).
- Monitor default rate drift vs. ~6.68% on train/holdout.
- Re-score volume / feature null rates against training medians.
- Prefer setting a UC alias after formal promotion so consumers do not silently pick a future version.

### Known gaps left for the Model Risk Analyst agent

- No documented PSI / CSI, calibration plots, or residual analysis.
- No approval record, challenger comparison, or go-live checklist.
- Alias / stage governance not implemented.

---

## 10. How to reproduce

```bash
# From the credit_model_maven_llmops_demo repo root:
databricks auth login --host https://dbc-88df4c2c-4033.cloud.databricks.com
# Requires secret scope lennon_kaggle / key api_token (KAGGLE_API_TOKEN)

databricks bundle validate -t dev --profile <profile>
databricks bundle deploy  -t dev --profile <profile>
databricks bundle run train_credit_pd -t dev --profile <profile>
```

Verify:

```sql
SELECT * FROM llmops_dev.lennon_jcruz.credit_pd_metrics;
-- Model: llmops_dev.lennon_jcruz.credit_pd_model (version 1 from successful run)
```

Config: `project_config.yml`  
Notebook: `notebooks/01_ingest_and_train.py`  
Library mirror: `src/credit_model_maven_llmops_demo/`
