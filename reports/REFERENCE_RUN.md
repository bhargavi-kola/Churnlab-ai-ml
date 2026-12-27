# Reference run · measured, synthetic data

Command: `python train.py --rows 3600 --seed 42`

Python 3.12 with scikit-learn 1.8.0, pandas 2.2.3 and numpy 2.3.5.

All records are synthetic. Metrics are from the actual trained model and do not imply real-world accuracy.

| Partition | Rows |
|---|---:|
| Training | 2160 |
| Validation | 720 |
| Held-out test | 720 |

Dataset churn rate: 37.1%

## Training-only cross-validation

| Model | Mean ROC AUC | Std deviation |
|---|---:|---:|
| Logistic regression | 0.779 | 0.007 |
| Random forest | 0.760 | 0.006 |

Selected model: **Logistic regression**. Validation threshold: **0.34** (validation F1 0.686).

## Test results

| Metric | Selected threshold | Default threshold 0.50 |
|---|---:|---:|
| ROC AUC | 0.789 | 0.789 |
| Average precision | 0.687 | 0.687 |
| Accuracy | 0.682 | 0.710 |
| Precision | 0.550 | 0.629 |
| Recall | 0.779 | 0.528 |
| F1 | 0.645 | 0.574 |
| Brier score (lower better) | 0.178 | 0.178 |

| Actual / predicted | Stay | Churn |
|---|---:|---:|
| Stay | 283 | 170 |
| Churn | 59 | 208 |

At the chosen threshold, recall improves at the expense of precision and overall accuracy compared with 0.50. The held-out test was not used to choose the threshold.

![Evaluation chart](evaluation.svg)

See raw results in [reference_metrics.json](reference_metrics.json). Actual output may vary slightly across package versions. The model is not intended for customer decisions.
