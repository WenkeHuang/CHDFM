import argparse
import json
import os
import re
from typing import Dict, Iterable, Tuple

LABELS = [
    "Normal",
    "Functional Single Ventricle",
    "Hypoplastic Ventricles",
    "Atrioventricular Septal Defect",
]

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{\s*(.*?)\s*\}", re.IGNORECASE | re.DOTALL)

ALIASES = {
    "NORMAL": "Normal",
    "FSV": "Functional Single Ventricle",
    "FUNCTIONAL SINGLE VENTRICLE": "Functional Single Ventricle",
    "HV": "Hypoplastic Ventricles",
    "HYPOPLASTIC VENTRICLES": "Hypoplastic Ventricles",
    "AVSD": "Atrioventricular Septal Defect",
    "ATRIOVENTRICULAR SEPTAL DEFECT": "Atrioventricular Septal Defect",
}


def normalize_label(text: str) -> str:
    if not text:
        return ""
    normalized = re.sub(r"\s+", " ", str(text).replace(r"\ ", " ").strip())
    return ALIASES.get(normalized.upper(), normalized)


def extract_prediction(text: str) -> str:
    if not text:
        return ""
    match = ANSWER_RE.search(text)
    if match:
        return normalize_label(match.group(1))
    match = BOXED_RE.search(text)
    if match:
        return normalize_label(match.group(1))
    return ""


def compute_metrics(results: Iterable[Dict]) -> Tuple[float, Dict[str, float], int]:
    totals = {label: 0 for label in LABELS}
    corrects = {label: 0 for label in LABELS}
    total = 0
    correct = 0

    for row in results:
        gt = normalize_label(row.get("answer", ""))
        if gt not in totals:
            continue

        # Prefer the accuracy/correct flag that was already computed by the
        # main eval pipeline. This avoids under-counting when the model output
        # is semantically correct but the formatting is slightly off.
        row_correct = row.get("correct", None)
        if row_correct is None:
            row_accuracy = row.get("accuracy", None)
            if row_accuracy is not None:
                try:
                    row_correct = float(row_accuracy) > 0
                except (TypeError, ValueError):
                    row_correct = None

        # Fall back to local extraction only when per-row correctness is absent.
        if row_correct is None:
            pred = extract_prediction(row.get("prediction", ""))
            row_correct = pred == gt

        totals[gt] += 1
        total += 1
        if row_correct:
            corrects[gt] += 1
            correct += 1

    recalls = {
        label: (corrects[label] / totals[label] if totals[label] else 0.0)
        for label in LABELS
    }
    accuracy = correct / total if total else 0.0
    return accuracy, recalls, total


def summarize(split_dir: str) -> Dict:
    input_path = os.path.join(split_dir, "chd.json")
    with open(input_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    accuracy, recalls, total = compute_metrics(payload.get("results", []))
    summary = {
        "input_path": input_path,
        "total": total,
        "accuracy": accuracy,
        "normal_recall": recalls["Normal"],
        "fsv_recall": recalls["Functional Single Ventricle"],
        "hv_recall": recalls["Hypoplastic Ventricles"],
        "avsd_recall": recalls["Atrioventricular Septal Defect"],
    }

    output_path = os.path.join(split_dir, "summary.json")
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize CHD eval outputs.")
    parser.add_argument("--base-dir", required=True, help="Eval directory containing test/ood subdirs.")
    args = parser.parse_args()

    final_summary = {}
    for split in ("test", "ood"):
        split_dir = os.path.join(args.base_dir, split)
        if os.path.exists(os.path.join(split_dir, "chd.json")):
            final_summary[split] = summarize(split_dir)

    print(json.dumps(final_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
