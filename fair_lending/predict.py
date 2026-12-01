"""Score raw HMDA-format rows with a saved research model."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from fair_lending.data import prepare_features


def predict_csv(model_path, input_path, output_path):
    bundle = joblib.load(model_path)
    raw = pd.read_csv(input_path, dtype={"respondent_id": "string"}, low_memory=False)
    probabilities = bundle["pipeline"].predict_proba(prepare_features(raw))[:, 1]
    output = pd.DataFrame({
        "row_number": range(len(raw)),
        "historical_approval_score": probabilities,
        "predicted_historical_approval": (probabilities >= bundle["threshold"]).astype(int),
        "threshold": bundle["threshold"],
    })
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="artifacts/model.joblib")
    parser.add_argument("--input", required=True, help="CSV with the raw feature columns listed in README")
    parser.add_argument("--output", default="artifacts/predictions.csv")
    args = parser.parse_args()
    output = predict_csv(args.model, args.input, args.output)
    print(f"Wrote {len(output):,} research predictions to {args.output}")


if __name__ == "__main__":
    main()
