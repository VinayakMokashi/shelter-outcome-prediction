# Animal Shelter Outcome Prediction

Predicting the **outcome** of a cat or dog entering the **Austin Animal Center (AAC)** — using **only the information available at intake time**[^hasname].

Given who an animal is and how it arrived (species, age, sex, intake type/condition, breed, color, time of arrival, …), the model predicts what will happen to it: **Adoption, Transfer, Return to Owner, Euthanasia, Died, or Other**. Because these predictions use only intake-time features[^hasname], they could help shelter staff triage animals and plan capacity.

> This was the final project for **DATA 1030 – Hands-on Data Science** at Brown University.
> The report ([`report/data1030_report.pdf`](report/data1030_report.pdf)) and the slide deck ([`Presentation/data1030_final_presentation.pdf`](Presentation/data1030_final_presentation.pdf)) are the original December 2025 submission, with the full write-up, methodology and discussion.
> Their numbers come from the run before the data fix described under [Approach](#approach); the current numbers are in this README.

---

## Problem framing

- **Task:** multiclass classification of `outcome_type` (6 classes).
- **Species:** cats and dogs only.
- **Constraint (no data leakage):** only features known *at intake* are used. Outcome-time fields (e.g. age/sex recorded at outcome, outcome datetime) are dropped so the model reflects a realistic "predict-at-arrival" scenario.
- **Caveat:** `HasName` comes from the intake table, but its names match the outcome table for every animal (noted in `Data_Extraction.ipynb`), so it may record a name given during the stay rather than at arrival.
- **Class imbalance:** outcomes are highly imbalanced: Adoption 50.2%, Transfer 31.7%, Return to Owner 13.7%, Euthanasia 3.3%, Died 1.0%, Other 0.2%. Models are evaluated with the **macro-averaged F2 score**, which weights recall higher than precision and treats every class equally — important when the rare outcomes are the ones we most want to catch.

---

## Dataset

Source: [Austin Animal Center Intakes & Outcomes](https://data.austintexas.gov/) (open data).

After cleaning, merging intakes with outcomes, and engineering features, the modelling table has **145,471 rows**, **13 features** and the target. A full column-by-column description is in [`data/Dataset Description.txt`](data/Dataset%20Description.txt). In brief:

| Feature | Type | Notes |
|---|---|---|
| `visit_count` | numeric | how many times the animal has entered the shelter |
| `intake_type` | categorical | Stray, Owner Surrender, Public Assist, … |
| `intake_condition` | categorical | Normal, Injured, Sick, Neonatal, … (20 values) |
| `animal_type` | categorical | Cat or Dog |
| `HasName` | binary | whether the intake record has a name (see the caveat above) |
| `intake_month_num`, `intake_weekday_num`, `intake_hour` | cyclical | encoded as sine/cosine pairs |
| `breed`, `color` | high-cardinality categorical | 2,760 breeds / 623 colors |
| `intactness` | categorical | intact / not_intact / unknown (spay-neuter status) |
| `sex` | categorical | female / male / unknown |
| `age_days_intake` | numeric | age in days at intake |
| **`outcome_type`** | categorical | **target** — 6 classes |

### Getting the data

The raw and processed CSVs are large and are **not stored in this repo**. Download them and place them in `data/`:

- **Data (CSVs):** https://drive.google.com/drive/folders/1wF2DhvBdwzhu8MxORFRXhM7_FQDj2ZdW?usp=sharing

> Until they are re-uploaded, the two processed CSVs in that folder (`merged_outcomes_intakes.csv`, `data_for_modelling.csv`) are the versions from before the data fix described under [Approach](#approach). Running `Data_Extraction` and `Exploration` on the raw CSVs writes the corrected ones.

Expected files in `data/` after download:

```
data/
├── aac_intakes.csv              # raw intakes
├── aac_outcomes.csv             # raw outcomes
├── merged_outcomes_intakes.csv  # intakes joined to outcomes
├── data_for_modelling.csv       # cleaned, feature-engineered modelling table
└── Dataset Description.txt       # column dictionary (in repo)
```

---

## Approach

1. **Data extraction & cleaning** — merge intakes and outcomes on animal, keep cats/dogs, drop leakage-prone columns, derive `intactness`/`sex`, and build `visit_count` and `HasName`.
2. **Feature engineering** — split intake datetime into month/weekday/hour and encode them **cyclically** (sin/cos); one-hot encode categoricals; standard-scale numerics.
3. **Modelling** — four model families, each tuned over a hyperparameter grid across **5 random seeds** with a **stratified 60/20/20 train/validation/test split**. Class imbalance is handled with class weights. The primary metric is **macro F2**.
4. **Interpretation** — permutation importance, XGBoost's built-in importances, and **SHAP** (global + local explanations) to understand *why* the model predicts what it does.

> ⚙️ For tractable tuning, the modelling notebooks fit on a **10% random sample** (14,547 rows → 8,728 train / 2,909 val / 2,910 test), drawn with `df.sample(frac=0.1, random_state=42)` in each `Finals_*` notebook.

> **Re-run on the corrected data (30 Nov 2026):** the intake/outcome filter in `Data_Extraction.ipynb` used to compare age strings alphabetically (so '9 months' counted as older than '10 months') and removed 10,368 of the 145,603 merged rows. It now compares intake and outcome dates, and the modelling table grew from 135,206 to 145,471 rows. Every notebook was then re-run with the same seeds and grids; the row counts, scores and plots in this README come from that re-run.

---

## Results

Models are compared against a baseline that always predicts the majority class, Adoption (**test macro F2 = 0.1390**). All numbers are **mean ± standard deviation across 5 seeds**. As the notebooks print them, the validation ± is a sample SD (pandas `std`, ddof = 1) and the test ± is a population SD (`np.std`, ddof = 0).

| Model | Validation F2 | Test F2 |
|---|---|---|
| **XGBoost** ⭐ | **0.3991 ± 0.0158** | 0.3813 ± 0.0129 |
| Random Forest | 0.3917 ± 0.0160 | 0.3842 ± 0.0185 |
| SVM (RBF) | 0.3780 ± 0.0180 | 0.3770 ± 0.0198 |
| Logistic Regression (ElasticNet) | 0.3276 ± 0.0114 | 0.3228 ± 0.0108 |
| Baseline (always Adoption) | 0.1391 | 0.1390 |

⭐ marks the final model, chosen on mean validation F2; bold marks the best validation score.

Validation F2 comes from the single configuration with the best mean validation score across the 5 seeds. Test F2 averages the best model from each seed, and those can differ in configuration (XGBoost's per-seed best models used `max_depth` 10, 20, 10, 20 and 5).

XGBoost, random forest and SVM reach about **2.7–2.8×** the baseline F2 on test (XGBoost 2.74×, random forest 2.76×, SVM 2.71×). **XGBoost** stays the final model because it has the best mean validation F2, but its lead over random forest (0.3991 vs 0.3917) is smaller than either model's seed-to-seed SD (0.0158 and 0.0160). XGBoost's validation score is also somewhat optimistic, because early stopping picks its number of trees on the same validation set. On test, XGBoost, random forest and SVM are close, within the seed-to-seed spread; random forest's mean is 0.003 higher than XGBoost's (0.3842 vs 0.3813). The configuration with the best mean validation F2 uses `max_depth = 20` with `reg_alpha = 1`, `reg_lambda = 1` and early stopping.

In the ElasticNet search, 143 of the 240 fits (5 seeds × 48 settings), including all five per-seed best models, stopped at `max_iter = 1000` without converging (scikit-learn's `ConvergenceWarning`).

<p align="center">
  <img src="figures/aggregated_test_scores.png" width="48%" alt="Aggregated test scores across models"/>
  <img src="figures/confusion_matrix_normalized_XGB_test.png" width="48%" alt="Normalized confusion matrix, XGBoost test set"/>
</p>

### What drives the predictions (SHAP)

Global SHAP importances for the final model (absolute SHAP values summed over its 2,910 test rows and all classes) rank **age at intake** first, then **having no name**[^hasname] and a **Normal intake condition**. Species (cat) comes 4th, and five of the six time-of-intake terms (sine and cosine of weekday, hour and month) come 5th to 9th, ahead of owner-surrender intake (10th); spay/neuter status comes 15th (not intact) and 17th (intact). Permutation importance puts the same three features first, in the same order, and ranks owner-surrender intake 4th, but it has only three time terms in its top 20 (weekday cosine 6th, month cosine 10th, hour cosine 15th) and ranks species 14th.

[^hasname]: The name flag (`HasName`) may carry later information. It comes from the intake record, but intake and outcome names match for every animal (noted in `Data_Extraction.ipynb`), so a name given during the stay can look as if it was known at intake. Having no name ranks 2nd in both the SHAP and the permutation-importance rankings.

<p align="center">
  <img src="figures/global_shap_importance.png" width="60%" alt="Global SHAP feature importance"/>
</p>

More plots — hyperparameter heatmaps, per-feature outcome breakdowns, per-class local SHAP explanations, and interactive SHAP force plots (HTML) — are in [`figures/`](figures/).

---

## Repository layout

```
.
├── data/          # dataset dictionary (CSVs downloaded separately — see above)
├── src/           # all notebooks: extraction → EDA → modelling → interpretation
├── figures/       # every generated plot (EDA, tuning, confusion matrices, SHAP)
├── results/       # saved model artifacts (.pkl — downloaded separately, see below)
├── report/        # final PDF report (original Dec 2025 submission)
├── Presentation/  # final presentation slides (PDF, original Dec 2025 submission)
├── data1030.yml   # Conda environment specification
├── requirements.txt  # pip alternative to the Conda env
└── LICENSE        # MIT
```

### Notebooks (`src/`), in the order they should be run

| Notebook | Purpose |
|---|---|
| `Data_Extraction.ipynb` | Load raw CSVs, merge intakes + outcomes, clean, produce `merged_outcomes_intakes.csv` |
| `Exploration.ipynb` | EDA, feature engineering, and the plots in `figures/`; writes `data_for_modelling.csv` |
| `Finals_LogisticRegression.ipynb` | ElasticNet logistic regression pipeline + tuning |
| `Finals_RF.ipynb` | Random Forest pipeline + tuning |
| `Finals_SVM.ipynb` | SVM (RBF) pipeline + tuning |
| `Finals_XGB.ipynb` | XGBoost pipeline + tuning (final model) |
| `Global_Feature_Importance_XGB.ipynb` | Permutation importance, XGBoost importances, global SHAP |
| `SHAP_XGB - Local+Global.ipynb` | Global + per-class local SHAP explanations |

Each modelling notebook saves its tuning artifacts to `results/pipeline_results_<model>.pkl`.

---

## How to run

### 1. Set up the environment

**Option A — Conda (recommended, reproduces the exact versions):**

```bash
conda env create -f data1030.yml
conda activate data1030
python -c "import numpy, pandas, sklearn, xgboost, shap; print('OK')"
```

**Option B — pip / venv:**

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Key packages: Python 3.12, numpy 2.2, pandas 2.2, scikit-learn 1.6, xgboost 3.0, shap 0.47, matplotlib 3.10, seaborn 0.13.

### 2. Get the data

Download the CSVs from the [data Drive folder](https://drive.google.com/drive/folders/1wF2DhvBdwzhu8MxORFRXhM7_FQDj2ZdW?usp=sharing) into `data/` (see [Getting the data](#getting-the-data)).

### 3a. Reproduce everything from scratch

```bash
jupyter lab   # or: jupyter notebook
```

Run the notebooks in `src/` in the order listed above. `Data_Extraction` → `Exploration` regenerate the processed data and figures; the `Finals_*` notebooks train and tune the models.

### 3b. Just load the trained models

Training/tuning is compute-heavy, so the saved artifacts are hosted separately. Download them into `results/`:

- **Results (.pkl artifacts):** https://drive.google.com/drive/folders/1rUGrAiCm9zcT76vAWFSQJfdOqtGtUpvF?usp=sharing

> Until they are re-uploaded, the pickles in that folder come from the run before the data fix described under [Approach](#approach). Re-running the notebooks writes the corrected ones to `results/`.

Then load, e.g. the final XGBoost model. The saved preprocessors refer to two helper functions by name, so define `encode_cyclical` and `get_cyclical_feature_names` first (copy them, with `import numpy as np` and `import pandas as pd`, from the fifth cell of `SHAP_XGB - Local+Global.ipynb` or of any `Finals_*` notebook). Otherwise `pickle.load` fails with `AttributeError: Can't get attribute 'encode_cyclical'`.

```python
import pickle
# define encode_cyclical and get_cyclical_feature_names first (see above)
with open("results/final_model_XGB_results.pkl", "rb") as f:
    results = pickle.load(f)
```

---

## Environment details

- **Env name:** `data1030`
- **Python:** 3.12.10 (the November 2026 re-run used Python 3.12.3 with the same package versions)
- Full pinned spec in [`data1030.yml`](data1030.yml) (Conda) and [`requirements.txt`](requirements.txt) (pip).

## License

Released under the [MIT License](LICENSE). © 2025 Vinayak Mokashi.

Data © Austin Animal Center / City of Austin, distributed under the City of Austin open-data terms.
