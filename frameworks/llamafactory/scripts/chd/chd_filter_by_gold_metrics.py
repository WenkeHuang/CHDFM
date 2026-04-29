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
        description="Filter a CHD dataset by gold metrics consistency derived from chamber/flow concepts."
    )
    parser.add_argument(
        "--source-dir",
        default=(
            "${CHDFM_DATA_ROOT}/"
            "chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/"
            "old-version/pre_golden_metrics/ablation_outputs/"
            "chd_nonclassic_ablation_normal1500/hv_nonclassic_only"
        ),
        help="Directory containing train/test/ood jsonl files.",
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "${CHDFM_DATA_ROOT}/"
            "chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/"
            "processed_datasets/hv_nonclassic_only_gold_metrics"
        ),
        help="Output directory for filtered train/test/ood jsonl files and summaries.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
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


def load_rows(path: Path) -> list[dict]:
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


def build_distribution_by_class(split_rows: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for split in SPLITS:
        counter = Counter()
        cases = defaultdict(set)
        for row in split_rows[split]:
            diagnosis = str(row["diagnosis"]).strip()
            counter[diagnosis] += 1
            cases[diagnosis].add(row_case_key(row))
        for diagnosis in LABELS:
            rows.append(
                {
                    "split": split,
                    "diagnosis": diagnosis,
                    "sample_count": counter.get(diagnosis, 0),
                    "case_count": len(cases.get(diagnosis, set())),
                }
            )
    return rows


def build_mismatch_rows(mismatch_rows_by_split: dict[str, list[dict]]) -> list[dict]:
    summary_rows = []
    for split in SPLITS:
        transition_counter = Counter()
        case_sets = defaultdict(set)
        for row in mismatch_rows_by_split[split]:
            expected = expected_diagnosis(row) or "UNKNOWN"
            actual = str(row.get("diagnosis")).strip()
            key = (actual, expected)
            transition_counter[key] += 1
            case_sets[key].add(row_case_key(row))
        for actual, expected in sorted(transition_counter):
            summary_rows.append(
                {
                    "split": split,
                    "actual_diagnosis": actual,
                    "gold_diagnosis": expected,
                    "removed_sample_count": transition_counter[(actual, expected)],
                    "removed_case_count": len(case_sets[(actual, expected)]),
                }
            )
    return summary_rows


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

    filtered_rows_by_split = {}
    mismatch_rows_by_split = {}
    summary = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "filter_rule": {
            "Normal": "Flow Number = Two and Flow Pattern = Equal",
            "Functional Single Ventricle": "Flow Number = Single and Chamber Number in {1, 2}",
            "Hypoplastic Ventricles": "Flow Number = Two and Flow Pattern = Unequal",
            "Atrioventricular Septal Defect": "Flow Number = Single and Chamber Number in {3, 4}",
        },
        "split_sizes_before": {},
        "split_sizes_after": {},
        "removed_counts": {},
        "class_counts_after": {},
        "mismatch_transitions": {},
    }

    for split in SPLITS:
        source_rows = load_rows(source_dir / f"{split}.jsonl")
        kept_rows = []
        mismatch_rows = []

        for row in source_rows:
            gold_label = expected_diagnosis(row)
            if gold_label == row.get("diagnosis"):
                kept_rows.append(row)
            else:
                mismatch_rows.append(row)

        filtered_rows_by_split[split] = kept_rows
        mismatch_rows_by_split[split] = mismatch_rows
        write_jsonl(output_dir / f"{split}.jsonl", kept_rows, args.overwrite)

        summary["split_sizes_before"][split] = len(source_rows)
        summary["split_sizes_after"][split] = len(kept_rows)
        summary["removed_counts"][split] = len(mismatch_rows)

        class_counter = Counter(str(row["diagnosis"]).strip() for row in kept_rows)
        summary["class_counts_after"][split] = {label: class_counter.get(label, 0) for label in LABELS}

        transition_counter = Counter()
        for row in mismatch_rows:
            actual = str(row.get("diagnosis")).strip()
            gold_label = expected_diagnosis(row) or "UNKNOWN"
            transition_counter[f"{actual} -> {gold_label}"] += 1
        summary["mismatch_transitions"][split] = dict(sorted(transition_counter.items()))

    summary["leakage_after_filter"] = compute_leakage(filtered_rows_by_split)

    distribution_by_class = build_distribution_by_class(filtered_rows_by_split)
    mismatch_summary = build_mismatch_rows(mismatch_rows_by_split)

    write_csv(
        output_dir / "distribution_by_class.csv",
        ["split", "diagnosis", "sample_count", "case_count"],
        distribution_by_class,
        args.overwrite,
    )
    write_csv(
        output_dir / "removed_mismatch_summary.csv",
        ["split", "actual_diagnosis", "gold_diagnosis", "removed_sample_count", "removed_case_count"],
        mismatch_summary,
        args.overwrite,
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
