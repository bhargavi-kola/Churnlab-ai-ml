"""Deterministic fictional subscription records. No external customer data."""
from __future__ import annotations
import numpy as np
import pandas as pd

NUMERIC = ["tenure_months", "monthly_charge", "support_tickets", "usage_hours", "late_payments"]
CATEGORICAL = ["contract", "payment_method", "internet_service", "autopay"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churn_next_month"
CHOICES = {
    "contract": ("Monthly", "Annual", "Two-year"),
    "payment_method": ("Card", "Bank transfer", "Manual"),
    "internet_service": ("Standard", "Fiber", "None"),
    "autopay": ("Yes", "No"),
}
RANGES = {
    "tenure_months": (0, 72),
    "monthly_charge": (0, 200),
    "support_tickets": (0, 20),
    "usage_hours": (0, 200),
    "late_payments": (0, 12),
}

def make_customers(n: int = 3600, seed: int = 42) -> pd.DataFrame:
    """Generate features observable before the target month; label is stochastic."""
    if n < 100:
        raise ValueError("Generate at least 100 customers")
    rng = np.random.default_rng(seed)
    contract = rng.choice(CHOICES["contract"], n, p=[.55, .30, .15])
    service = rng.choice(CHOICES["internet_service"], n, p=[.32, .58, .10])
    tenure = np.clip(rng.gamma(2.2, 13, n) + np.where(contract == "Monthly", 0, 15), 1, 72).astype(int)
    payment = rng.choice(CHOICES["payment_method"], n, p=[.44, .36, .20])
    autopay = np.where(rng.uniform(size=n) < np.where(payment == "Manual", .20, .67), "Yes", "No")
    charge = np.clip(rng.normal(64, 12, n) + np.where(service == "Fiber", 24, np.where(service == "None", -40, 0)), 18, 135).round(2)
    support = np.clip(rng.poisson(1.1 + .4 * (service == "Fiber"), n), 0, 10)
    usage = np.clip(rng.gamma(4, 7.5, n) + np.where(service == "None", -20, 8), 0, 140).round(1)
    late = np.clip(rng.poisson(.5 + .8 * (autopay == "No"), n), 0, 8)
    # A hidden rule, plus noise, creates plausible relationships for a learning demo.
    score = (-1.4 + 1.0 * (contract == "Monthly") - .7 * (contract == "Two-year")
             - .028 * tenure + .017 * (charge - 65) + .32 * support
             - .018 * (usage - 30) + .38 * late + .5 * (autopay == "No")
             + .3 * (payment == "Manual") + .55 * ((contract == "Monthly") & (support >= 3))
             + rng.normal(0, .55, n))
    probabilities = 1 / (1 + np.exp(-score))
    churn = rng.binomial(1, probabilities)
    df = pd.DataFrame({
        "customer_id": [f"DEMO-{i:05d}" for i in range(1, n + 1)],
        "tenure_months": tenure, "monthly_charge": charge, "support_tickets": support,
        "usage_hours": usage, "late_payments": late, "contract": contract,
        "payment_method": payment, "internet_service": service, "autopay": autopay,
        TARGET: churn,
    })
    # Introduce realistic missing observations, without touching the target.
    df.loc[rng.choice(n, max(1, int(.035 * n)), replace=False), "usage_hours"] = np.nan
    df.loc[rng.choice(n, max(1, int(.025 * n)), replace=False), "payment_method"] = np.nan
    return df

def validate_payload(payload: dict) -> pd.DataFrame:
    """Strict web/CLI validation. Missing measurements are allowed and imputed."""
    unknown = set(payload) - set(FEATURES)
    if unknown:
        raise ValueError("Unknown feature(s): " + ", ".join(sorted(unknown)))
    row = {}
    for key in NUMERIC:
        raw = payload.get(key)
        if raw is None or raw == "":
            row[key] = np.nan
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be numeric") from None
        low, high = RANGES[key]
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key} must be between {low} and {high}")
        if key in ("tenure_months", "support_tickets", "late_payments") and not value.is_integer():
            raise ValueError(f"{key} must be a whole number")
        row[key] = value
    for key in CATEGORICAL:
        value = payload.get(key)
        if value in (None, ""):
            row[key] = np.nan
        elif value in CHOICES[key]:
            row[key] = str(value)
        else:
            raise ValueError(f"{key} must be one of: {', '.join(CHOICES[key])}")
    if all(pd.isna(v) for v in row.values()):
        raise ValueError("Provide at least one feature")
    return pd.DataFrame([row], columns=FEATURES)
