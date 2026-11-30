# `results/`

Saved model/tuning artifacts (`.pkl`). These files are large (hundreds of MB each) and are
**not** stored in this repo. Download them from the
[results Drive folder](https://drive.google.com/drive/folders/1rUGrAiCm9zcT76vAWFSQJfdOqtGtUpvF?usp=sharing)
and place them here. Until they are re-uploaded, the pickles in that folder predate the Nov 2026
data fix (see the main [README](../README.md#approach)); re-running the notebooks writes the corrected ones here.

| File | Description |
|---|---|
| `pipeline_results_elasticnet.pkl` | Logistic Regression (ElasticNet) tuning results |
| `pipeline_results_rf.pkl` | Random Forest tuning results |
| `pipeline_results_svm.pkl` | SVM (RBF) tuning results |
| `pipeline_results_xgboost.pkl` | XGBoost tuning results |
| `final_model_XGB_results.pkl` | Final selected XGBoost model + metrics |

The saved preprocessors refer to two helper functions by name, so define `encode_cyclical` and
`get_cyclical_feature_names` before loading (copy them, with `import numpy as np` and `import pandas as pd`,
from the fifth cell of `src/SHAP_XGB - Local+Global.ipynb` or of any `src/Finals_*` notebook).
Otherwise `pickle.load` fails with `AttributeError: Can't get attribute 'encode_cyclical'`. Then load an artifact with:

```python
import pickle
# define encode_cyclical and get_cyclical_feature_names first (see above)
with open("results/final_model_XGB_results.pkl", "rb") as f:
    results = pickle.load(f)
```
