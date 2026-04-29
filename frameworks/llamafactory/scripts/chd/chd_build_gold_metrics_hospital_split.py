#!/usr/bin/env python3
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


LABELS = [
    "Normal",
    "Functional Single Ventricle",
    "Hypoplastic Ventricles",
    "Atrioventricular Septal Defect",
]

SPLITS = ["train", "test", "ood"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build CHD dataset under gold-metrics filtering and custom hospital-based split rules."
    )
    parser.add_argument("--source-dir", required=True, help="Source directory containing train/test/ood jsonl files.")
    parser.add_argument("--output-dir", required=True, help="Output directory for rebuilt train/test/ood jsonl files.")
    parser.add_argument(
        "--ood-hospitals",
        nargs="*",
        default=[],
        help="Hospitals to force into OOD if the row is not already in the original OOD split.",
    )
    parser.add_argument(
        "--train-only-hospitals",
        nargs="*",
        default=[],
        help="Hospitals to force into train if the row is not already in the original OOD split.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    return parser.parse_args()


def row_case_key(row: dict) -> str:
    return str(row.get("group_id") or row.get("case_id") or row.get("id"))


def normalize_chamber_num(value) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def normalize_flow_num(value) -> str:
    text = str(value).strip()
    lowered = text.lower()
    if lowered == "two":
        return "Two"
    if lowered == "single":
        return "Single"
    return text


def normalize_flow_pattern(value) -> str:
    text = str(value).strip()
    lowered = text.lower()
    if lowered == "equal":
        return "Equal"
    if lowered == "unequal":
        return "Unequal"
    return text


def expected_diagnosis(row: dict) -> str | None:
    chamber_num = normalize_chamber_num(row.get("chamber_num"))
    flow_num = normalize_flow_num(row.get("flow_num"))
    flow_pattern = normalize_flow_pattern(row.get("flow_pattern"))

    if flow_num == "Single":
        if chamber_num in {"3", "4"}:
            return "Atrioventricular Septal Defect"
        if chamber_num in {"1", "2"}:
            return "Functional Single Ventricle"
        return None

    if flow_num == "Two":
        if flow_pattern == "Unequal":
            return "Hypoplastic Ventricles"
        if flow_pattern == "Equal":
            return "Normal"
        return None

    return None


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_distribution_tables(split_rows: dict[str, list[dict]]):
    by_class = []
    by_hospital = []
    by_hospital_class = []

    for split in SPLITS:
        rows = split_rows[split]
        class_counter = Counter()
        class_cases = defaultdict(set)
        hospital_counter = Counter()
        hospital_cases = defaultdict(set)
        hospital_class_counter = Counter()
        hospital_class_cases = defaultdict(set)

        for row in rows:
            diagnosis = str(row["diagnosis"]).strip()
            hospital = str(row["hospital"]).strip()
            case_key = row_case_key(row)

            class_counter[diagnosis] += 1
            class_cases[diagnosis].add(case_key)

            hospital_counter[hospital] += 1
            hospital_cases[hospital].add(case_key)

            hospital_class_counter[(hospital, diagnosis)] += 1
            hospital_class_cases[(hospital, diagnosis)].add(case_key)

        for diagnosis in LABELS:
            by_class.append(
                {
                    "split": split,
                    "diagnosis": diagnosis,
                    "sample_count": class_counter.get(diagnosis, 0),
                    "case_count": len(class_cases.get(diagnosis, set())),
                }
            )

        for hospital in sorted(hospital_counter):
            by_hospital.append(
                {
                    "split": split,
                    "hospital": hospital,
                    "sample_count": hospital_counter[hospital],
                    "case_count": len(hospital_cases[hospital]),
                }
            )

        for hospital, diagnosis in sorted(hospital_class_counter):
            by_hospital_class.append(
                {
                    "split": split,
                    "hospital": hospital,
                    "diagnosis": diagnosis,
                    "sample_count": hospital_class_counter[(hospital, diagnosis)],
                    "case_count": len(hospital_class_cases[(hospital, diagnosis)]),
                }
            )

    return by_class, by_hospital, by_hospital_class


def build_removed_summary(removed_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    by_transition = Counter()
    by_transition_cases = defaultdict(set)
    by_hospital = Counter()
    by_hospital_cases = defaultdict(set)

    for row in removed_rows:
        split = row["_source_split"]
        hospital = str(row["hospital"]).strip()
        actual = str(row["diagnosis"]).strip()
        gold = expected_diagnosis(row) or "UNKNOWN"
        case_key = row_case_key(row)

        by_transition[(split, actual, gold)] += 1
        by_transition_cases[(split, actual, gold)].add(case_key)
        by_hospital[(split, hospital, actual, gold)] += 1
        by_hospital_cases[(split, hospital, actual, gold)].add(case_key)

    transition_rows = []
    for split, actual, gold in sorted(by_transition):
        transition_rows.append(
            {
                "split": split,
                "actual_diagnosis": actual,
                "gold_diagnosis": gold,
                "removed_sample_count": by_transition[(split, actual, gold)],
                "removed_case_count": len(by_transition_cases[(split, actual, gold)]),
            }
        )

    hospital_rows = []
    for split, hospital, actual, gold in sorted(by_hospital):
        hospital_rows.append(
            {
                "split": split,
                "hospital": hospital,
                "actual_diagnosis": actual,
                "gold_diagnosis": gold,
                "removed_sample_count": by_hospital[(split, hospital, actual, gold)],
                "removed_case_count": len(by_hospital_cases[(split, hospital, actual, gold)]),
            }
        )

    return transition_rows, hospital_rows


def compute_leakage(split_rows: dict[str, list[dict]]) -> dict:
    group_sets = {split: {row_case_key(row) for row in rows} for split, rows in split_rows.items()}
    train_test = group_sets["train"] & group_sets["test"]
    train_ood = group_sets["train"] & group_sets["ood"]
    test_ood = group_sets["test"] & group_sets["ood"]
    return {
        "train_test_overlap_count": len(train_test),
        "train_ood_overlap_count": len(train_ood),
        "test_ood_overlap_count": len(test_ood),
        "has_leakage": bool(train_test or train_ood or test_ood),
    }


def main():
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ood_hospitals = set(args.ood_hospitals)
    train_only_hospitals = set(args.train_only_hospitals)

    kept_rows = {split: [] for split in SPLITS}
    removed_rows = []
    split_sizes_before = {}

    for source_split in SPLITS:
        source_rows = load_jsonl(source_dir / f"{source_split}.jsonl")
        split_sizes_before[source_split] = len(source_rows)

        for row in source_rows:
            row["_source_split"] = source_split
            if expected_diagnosis(row) != row.get("diagnosis"):
                removed_rows.append(row)
                continue

            hospital = str(row["hospital"]).strip()
            if source_split == "ood":
                target_split = "ood"
            elif hospital in ood_hospitals:
                target_split = "ood"
            elif hospital in train_only_hospitals:
                target_split = "train"
            else:
                target_split = source_split

            clean_row = {k: v for k, v in row.items() if k != "_source_split"}
            kept_rows[target_split].append(clean_row)

    for split in SPLITS:
        write_jsonl(output_dir / f"{split}.jsonl", kept_rows[split], args.overwrite)

    by_class, by_hospital, by_hospital_class = build_distribution_tables(kept_rows)
    removed_summary, removed_by_hospital = build_removed_summary(removed_rows)

    write_csv(
        output_dir / "distribution_by_class.csv",
        ["split", "diagnosis", "sample_count", "case_count"],
        by_class,
        args.overwrite,
    )
    write_csv(
        output_dir / "distribution_by_hospital.csv",
        ["split", "hospital", "sample_count", "case_count"],
        by_hospital,
        args.overwrite,
    )
    write_csv(
        output_dir / "distribution_by_hospital_class.csv",
        ["split", "hospital", "diagnosis", "sample_count", "case_count"],
        by_hospital_class,
        args.overwrite,
    )
    write_csv(
        output_dir / "removed_mismatch_summary.csv",
        ["split", "actual_diagnosis", "gold_diagnosis", "removed_sample_count", "removed_case_count"],
        removed_summary,
        args.overwrite,
    )
    write_csv(
        output_dir / "removed_mismatch_by_hospital.csv",
        ["split", "hospital", "actual_diagnosis", "gold_diagnosis", "removed_sample_count", "removed_case_count"],
        removed_by_hospital,
        args.overwrite,
    )

    summary = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "gold_metrics_rule": {
            "Normal": "Flow Number = Two and Flow Pattern = Equal",
            "Functional Single Ventricle": "Flow Number = Single and Chamber Number in {1, 2}",
            "Hypoplastic Ventricles": "Flow Number = Two and Flow Pattern = Unequal",
            "Atrioventricular Septal Defect": "Flow Number = Single and Chamber Number in {3, 4}",
        },
        "hospital_split_rule": {
            "keep_original_ood": True,
            "ood_hospitals": sorted(ood_hospitals),
            "train_only_hospitals": sorted(train_only_hospitals),
        },
        "split_sizes_before": split_sizes_before,
        "split_sizes_after": {split: len(kept_rows[split]) for split in SPLITS},
        "removed_counts_total": len(removed_rows),
        "removed_counts_by_source_split": dict(Counter(row["_source_split"] for row in removed_rows)),
        "class_counts_after": {
            split: {label: Counter(row["diagnosis"] for row in kept_rows[split]).get(label, 0) for label in LABELS}
            for split in SPLITS
        },
        "hospital_counts_after": {
            split: dict(sorted(Counter(row["hospital"] for row in kept_rows[split]).items())) for split in SPLITS
        },
        "leakage_after": compute_leakage(kept_rows),
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
