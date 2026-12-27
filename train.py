"""CLI entry point: generate data, fit, evaluate, then write portable training outputs."""
import argparse
import json
from pathlib import Path
import joblib
import sklearn
import pandas as pd
import numpy as np
from churnlab.data import make_customers
from churnlab.model import train_and_evaluate

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    if not 100 <= args.rows <= 100000:
        parser.error("--rows must be between 100 and 100000")
    args.output.mkdir(parents=True, exist_ok=True)
    df = make_customers(args.rows, args.seed)
    model, report = train_and_evaluate(df, args.seed)
    report["versions"] = {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    joblib.dump({"pipeline": model, "threshold": report["threshold"]}, args.output / "model.joblib")
    df.to_csv(args.output / "synthetic_customers.csv", index=False)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected: {report['selected_model']}; threshold {report['threshold']:.2f}")
    print(f"Holdout: AUC {report['test']['roc_auc']:.3f} | F1 {report['test']['f1']:.3f} | "
          f"recall {report['test']['recall']:.3f} | precision {report['test']['precision']:.3f}")
    print(f"Reports and model saved to {args.output}")

if __name__ == "__main__":
    main()
