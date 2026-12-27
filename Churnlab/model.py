"""Fit only on the training partition; tune threshold on validation; report on test."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from .data import NUMERIC, CATEGORICAL, FEATURES, TARGET


def make_pipeline(kind: str, seed: int = 42):
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("category", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    if kind == "Logistic regression":
        classifier = LogisticRegression(max_iter=1500, random_state=seed)
    elif kind == "Random forest":
        classifier = RandomForestClassifier(n_estimators=150, max_depth=8,
                                            min_samples_leaf=6, random_state=seed, n_jobs=1)
    else:
        raise ValueError("Unknown model type")
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def partition_data(df: pd.DataFrame, seed: int = 42):
    """60/20/20 stratified split; no row or ID shared by the sets."""
    train, remainder = train_test_split(df, test_size=.4, stratify=df[TARGET], random_state=seed)
    validation, test = train_test_split(remainder, test_size=.5, stratify=remainder[TARGET], random_state=seed)
    return train, validation, test


def choose_threshold(probability, target):
    """Maximize F1 on the validation set, resolving ties near the conventional .5."""
    choices = np.linspace(.10, .90, 81)
    scored = [(f1_score(target, probability >= t, zero_division=0), -abs(t-.5), t) for t in choices]
    best_f1, _, threshold = max(scored)
    return float(threshold), float(best_f1)


def report_metrics(y, probabilities, threshold):
    predicted = probabilities >= threshold
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "brier_score": float(brier_score_loss(y, probabilities)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "n": int(len(y)),
        "churn_rate": float(np.mean(y)),
    }


def train_and_evaluate(df: pd.DataFrame, seed: int = 42):
    train, validation, test = partition_data(df, seed)
    X_train, y_train = train[FEATURES], train[TARGET]
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    candidates = {}
    for name in ["Logistic regression", "Random forest"]:
        pipeline = make_pipeline(name, seed)
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        candidates[name] = {"mean_cv_roc_auc": float(scores.mean()), "std_cv_roc_auc": float(scores.std()),
                            "fold_roc_auc": scores.tolist()}
    selected = max(candidates, key=lambda name: candidates[name]["mean_cv_roc_auc"])
    fitted = make_pipeline(selected, seed).fit(X_train, y_train)
    validation_probability = fitted.predict_proba(validation[FEATURES])[:, 1]
    threshold, val_f1 = choose_threshold(validation_probability, validation[TARGET])
    test_probability = fitted.predict_proba(test[FEATURES])[:, 1]
    fpr, tpr, _ = roc_curve(test[TARGET], test_probability)
    report = {
        "data": "100% synthetic, deterministic educational telecom-like data",
        "seed": seed,
        "split": {"train": len(train), "validation": len(validation), "test": len(test)},
        "dataset_churn_rate": float(df[TARGET].mean()),
        "candidates": candidates,
        "selected_model": selected,
        "threshold": threshold, "validation_f1": val_f1,
        "test": report_metrics(test[TARGET], test_probability, threshold),
        "test_default_threshold": report_metrics(test[TARGET], test_probability, .5),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }
    return fitted, report
