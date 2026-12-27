"""Score one fictional customer, supplied as a JSON object."""
from pathlib import Path
import argparse, json, joblib
from churnlab.data import validate_payload

ROOT = Path(__file__).resolve().parent

def score_customer(bundle, payload):
    frame = validate_payload(payload)
    probability = float(bundle["pipeline"].predict_proba(frame)[0, 1])
    threshold = float(bundle["threshold"])
    return {"churn_probability": probability, "threshold": threshold,
            "risk_flag": probability >= threshold,
            "notice": "Synthetic educational model; not a real customer recommendation."}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_input", help="Path to JSON customer data")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/model.joblib")
    args = parser.parse_args()
    try:
        # Only deserialize the locally generated artifact, never arbitrary untrusted model files.
        bundle = joblib.load(args.model)
        payload = json.loads(Path(args.json_input).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        print(json.dumps(score_customer(bundle, payload), indent=2))
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

if __name__ == "__main__":
    main()
