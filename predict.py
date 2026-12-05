"""Command-line prediction on a CSV of network flows.

    python predict.py data/sample/sample_traffic_unlabeled.csv -o predictions.csv
    python predict.py traffic.csv --binary-model "Random Forest" --multi-model XGBoost
"""
import argparse

import pandas as pd

from src.data_loader import read_any
from src.predictor import IDSPredictor


def main():
    ap = argparse.ArgumentParser(description="Detect cyberattacks in a CSV of network flows")
    ap.add_argument(
        "input",
        nargs="?",
        default="data/sample/sample_traffic_labeled.csv",
        help="CSV / parquet file in CIC-DDoS2019 (CICFlowMeter) format (default: demo sample)",
    )
    ap.add_argument("-o", "--output", default="predictions.csv")
    ap.add_argument("--binary-model", default=None, help="default: best binary model")
    ap.add_argument("--multi-model", default=None, help="default: best multiclass model")
    args = ap.parse_args()

    df = read_any(args.input)
    pred = IDSPredictor()
    res = pred.predict(df, args.binary_model, args.multi_model)
    out = pd.concat([df.reset_index(drop=True), res], axis=1)
    out.to_csv(args.output, index=False)

    n, n_att = len(res), int((res["Prediction"] == "Attack").sum())
    print(f"Total traffic records : {n:,}")
    print(f"Normal records        : {n - n_att:,}")
    print(f"Suspicious records    : {n_att:,} ({n_att / max(n, 1):.1%})")
    if n_att:
        print("Detected attack categories:")
        for k, v in res.loc[res['Prediction'] == 'Attack', 'Attack Category'].value_counts().items():
            print(f"   {k:<14}{v:>8,}")
    truth = pred.true_labels(df)
    if truth is not None:
        acc = (truth.values == res["Attack Category"].values).mean()
        print(f"Category accuracy vs. Label column: {acc:.4f}")
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
