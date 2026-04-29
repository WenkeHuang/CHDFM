#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


FOCUS_LABELS = ("Hypoplastic Ventricles", "Atrioventricular Septal Defect")


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize CHD constrained-eval metrics across experiments.")
    parser.add_argument("--root-dir", required=True, help="Directory containing experiment subdirs with metrics.json.")
    parser.add_argument("--output-json", default=None, help="Optional path to write the summary json.")
    parser.add_argument("--min-accuracy", type=float, default=0.9233, help="Minimum acceptable overall accuracy.")
    parser.add_argument("--target-hv", type=float, default=0.60, help="Target recall for HV.")
    parser.add_argument("--target-avsd", type=float, default=0.60, help="Target recall for AVSD.")
    return parser.parse_args()


def rank_key(row):
    hv = row["per_class"]["Hypoplastic Ventricles"]["recall"]
    avsd = row["per_class"]["Atrioventricular Septal Defect"]["recall"]
    acc = row["accuracy"]
    return (min(hv, avsd), hv + avsd, acc)


def main():
    args = parse_args()
    root = Path(args.root_dir)
    experiments = []
    for metrics_path in sorted(root.rglob("metrics.json")):
        if metrics_path.name != "metrics.json":
            continue
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        if "per_class" not in metrics:
            continue

        row = {
            "name": metrics_path.parent.parent.name if metrics_path.parent.name == "eval" else metrics_path.parent.name,
            "metrics_path": str(metrics_path),
            "accuracy": metrics["accuracy"],
            "unknown_pred": metrics["unknown_pred"],
            "per_class": metrics["per_class"],
            "pass_target": (
                metrics["accuracy"] >= args.min_accuracy
                and metrics["per_class"]["Hypoplastic Ventricles"]["recall"] >= args.target_hv
                and metrics["per_class"]["Atrioventricular Septal Defect"]["recall"] >= args.target_avsd
            ),
        }
        experiments.append(row)

    experiments.sort(key=rank_key, reverse=True)
    best = experiments[0] if experiments else None
    summary = {"root_dir": str(root), "experiments": experiments, "best": best}

    for row in experiments:
        hv = row["per_class"]["Hypoplastic Ventricles"]["recall"]
        avsd = row["per_class"]["Atrioventricular Septal Defect"]["recall"]
        print(
            json.dumps(
                {
                    "name": row["name"],
                    "accuracy": round(row["accuracy"], 6),
                    "hv_recall": round(hv, 6),
                    "avsd_recall": round(avsd, 6),
                    "unknown_pred": row["unknown_pred"],
                    "pass_target": row["pass_target"],
                },
                ensure_ascii=False,
            )
        )

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
