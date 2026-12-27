# Interview walkthrough and personal practice

This is an AI-assisted starter project, not evidence that you independently authored or mastered its code. Reproduce the baseline, complete your own changes, commit those changes with meaningful history, and explain only work you actually understand and performed.

## Explain in one minute (adapt after doing the work)

The project simulates a subscription business with a potential churn target. It has a reproducible pipeline to prepare numeric and categorical fields, selects one of two classification models by stratified training cross-validation, tunes the operating threshold on a separate validation set, and reports performance on held-out customers. A local browser demo scores fictional profiles. The results are educational because the source data is synthetic.

## Study path

1. **Data:** Open `churnlab/data.py`, run training, and inspect `artifacts/synthetic_customers.csv`. Compute mean tenure, missing rate, class balance, and churn rate by contract type. Add your own exploratory analysis file.
2. **Validation:** Trace `partition_data` and write a test that all three partitions preserve both classes. Explain why a customer ID is excluded and why preprocessing belongs inside the model pipeline.
3. **Models:** Change one random-forest hyperparameter. Rerun and record the CV comparison. Do not report a metric improvement unless it actually occurs. Explain linear logistic regression versus tree ensembles.
4. **Metrics:** Recompute precision, recall, and F1 from the test confusion matrix. Plot threshold vs validation F1 using a separate validation analysis and show why the best threshold is not necessarily 0.5.
5. **Application:** Add another fictional profile preset or a validation error detail in the UI. Write a test and explain how the POST request becomes a pandas DataFrame and then a probability.
6. **Documentation:** Add screenshots of your own successful run, a contribution log, and limits to the README. Commit the changes using Git.

## Likely technical questions

- **What is churn?** Binary next-month cancellation in the simulated scenario. Actual businesses must define the target time window and observation date explicitly.
- **Why synthetic data?** It avoids exposing customer records and ensures reproducibility, but measured performance is not transferable to real users.
- **Why stratification?** It approximately retains class prevalence in each fold/partition, reducing evaluation instability.
- **What is leakage?** Using a field or transformation learned from unavailable future/holdout information. The feature set excludes identifiers and target; imputation and encoding are part of the fitted pipeline.
- **Why one-hot encoding?** Unordered categories have no appropriate numeric rank. One-hot encoding represents categories separately; unknown categories are ignored safely internally, while the public prediction UI validates supported values.
- **What is a logistic-regression probability?** The sigmoid of a linear combination of encoded features. The forest estimates class proportions across trees; either probability may be miscalibrated.
- **Why ROC AUC and F1?** ROC AUC measures ranking across thresholds; F1 combines precision and recall at a chosen threshold. Average precision is also useful for imbalance.
- **What do FP and FN mean?** An FP falsely flags a staying customer; an FN misses a future churn case. Threshold changes trade these off.
- **Why tune on validation?** Selecting based on test outcomes contaminates the final estimate and may overfit the test set.
- **What would production require?** Real consented data, time-aware splits, business costs, monitoring, calibration and privacy/fairness review. A local demo is not a production retention engine.

## Portfolio text — only after personal practice

Suggested honest wording, adapted to actual contributions:

> ChurnLab — AI-assisted machine learning portfolio project using Python, pandas and scikit-learn. Reproduced a synthetic-data pipeline, evaluated models with leakage-safe train/validation/test splitting, and implemented/tested [your verified contribution]. Demonstrated an interactive local prediction workflow and documented limitations.

Avoid claiming production data, customers impacted, independent authorship, or model accuracy across real businesses. Add metrics only from a reproducible run that you can explain.
