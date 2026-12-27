# ChurnLab · Customer Risk Explorer

A practical **AI-assisted portfolio learning project** implementing a reproducible customer churn pipeline with Python, pandas, scikit-learn and a local web dashboard. Learn it, run it, modify it, test it and document your own contributions before describing the project as your work in a résumé or interview.

> **Scope:** The dataset is entirely simulated; there is no real customer data. Results demonstrate the ML workflow, not production accuracy or business impact. No paid APIs or credentials are needed.

## What the application does

- Generates 3,600 deterministic synthetic subscription records by default, with nine pre-outcome customer features and a stochastic next-month churn label.
- Splits customers into disjoint train (60%), validation (20%) and test (20%) partitions using stratification.
- Builds leakage-safe scikit-learn pipelines with median numeric imputation, scaling, categorical imputation and one-hot encoding.
- Compares logistic regression and random forest using four-fold stratified cross-validation **only on training data**.
- Fits the selected model on training rows, chooses a classification threshold on validation data, and evaluates once on unseen test data.
- Reports ROC AUC, average precision, precision, recall, F1, accuracy, Brier score and a confusion matrix.
- Supports local JSON/CLI prediction and an interactive local web app showing the model metrics, ROC curve and predicted risk flag.

## Run locally

Tested with Python 3.12. Use Python 3.11+ (the pinned packages require a supported Python version).

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python predict.py example_customer.json
python app.py --port 8765
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) on the machine where the application runs. Try the **Stable example** and **At-risk example**, then click **Evaluate profile**. Compare the risk estimates. Change one field at a time and observe the effect. Stop the server with Ctrl+C.

The dashboard intentionally binds to localhost only; it is not a production web server. Prediction data is processed locally and the app does not send it elsewhere.

### Test

```bash
python -m unittest discover -s tests -v
```

The tests cover reproducible data, missing records, disjoint splits, no ID/label features, score ranges, invalid inputs, and actual local HTTP routes including a prediction request and rejected invalid input.

## Project layout

```
churnlab/
  data.py         # deterministic synthetic data / input validation
  model.py        # preprocessing, model selection, threshold and metrics
train.py          # generate and train reproducibly
predict.py        # JSON to probability / risk flag
app.py            # local HTTP server: browser UI and JSON endpoints
web/index.html    # self-contained responsive dashboard
tests/            # unittest checks
reports/          # reference results from an actual default run
example_customer.json
requirements.txt
INTERVIEW.md
```

`python train.py` writes `artifacts/synthetic_customers.csv`, `artifacts/metrics.json`, and `artifacts/model.joblib`. The generated artifact folder is ignored by Git. The zip includes the source and reference run results; train the model on your own machine. Do not load untrusted joblib/pickle files; use only an artifact you generated from the supplied source.

## Data dictionary

| Feature | Definition |
|---|---|
| tenure_months | Months since subscription began |
| monthly_charge | Simulated dollar charge for a month |
| support_tickets | Number of tickets in prior observation window |
| usage_hours | Simulated recent service usage, hours |
| late_payments | Count of recent late payments |
| contract | Monthly, Annual, Two-year |
| payment_method | Card, Bank transfer, Manual |
| internet_service | Standard, Fiber, None |
| autopay | Yes or No |
| churn_next_month | Simulated binary next-month cancellation outcome (target) |

`customer_id` is only a fictional record identifier; it is never a model feature. Missing values are injected in two fields to exercise imputation. The data-generation logic is visible in `churnlab/data.py`; the stochastic label is designed for this example and should not be used as a substitute for real customer history.

## Model selection and evaluation

The training pipeline prevents leakage because all imputers, scalers and encoders are fitted inside each training CV fold. Model selection uses mean CV ROC AUC. The operating threshold maximizes F1 on validation data, while held-out metrics and a default-0.5 comparison are reported without adjusting the threshold based on test performance.

The probability output is a model estimate on fictional data, not a calibrated real-world risk. Brier score provides one probability-quality measure, but calibration would need additional analysis. Real deployment would also require authorized production data, chronological splitting, drift monitoring, privacy and fairness review, and cost-based threshold choice.

See [reports/REFERENCE_RUN.md](reports/REFERENCE_RUN.md) for measured results and [INTERVIEW.md](INTERVIEW.md) for a study and contribution guide.
