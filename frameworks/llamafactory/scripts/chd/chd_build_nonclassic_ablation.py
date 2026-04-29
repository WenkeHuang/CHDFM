#!/usr/bin/env python3
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


VARIANTS = {
    "classic_only": {
        "keep_hv_nonclassic": False,
        "keep_avsd_nonclassic": False,
    },
    "hv_nonclassic_only": {
        "keep_hv_nonclassic": True,
        "keep_avsd_nonclassic": False,
    },
    "avsd_nonclassic_only": {
        "keep_hv_nonclassic": False,
        "keep_avsd_nonclassic": True,
    },
    "hv_avsd_nonclassic": {
        "keep_hv_nonclassic": True,
        "keep_avsd_nonclassic": True,
    },
}

LABELS = [
    "Normal",
    "Functional Single Ventricle",
    "Hypoplastic Ventricles",
    "Atrioventricular Septal Defect",
]

SPLITS = ["train", "test", "ood"]

DATASET_TAGS = {
    "formatting": "sharegpt",
    "columns": {"messages": "messages", "images": "images"},
    "tags": {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Build CHD non-classic ablation datasets from the normal1500 SFT parent set.")
    parser.add_argument(
        "--source-dir",
        default="${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_hospital_balanced_70_30_normal1500_sft",
        help="Parent SFT dataset directory containing train/test/ood jsonl files.",
    )
    parser.add_argument(
        "--output-root",
        default="${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/ablation_outputs/chd_nonclassic_ablation_normal1500",
        help="Root directory for the four ablation datasets.",
    )
    parser.add_argument(
        "--dataset-info-path",
        default="${CHDFM_REPO_ROOT}/frameworks/llamafactory/data/dataset_info.json",
        help="Path to LLaMA-Factory dataset_info.json.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(VARIANTS.keys()),
        choices=list(VARIANTS.keys()),
        help="Subset of ablation variants to build.",
    )
    parser.add_argument(
        "--register-dataset-info",
        action="store_true",
        help="Register generated train/test/ood jsonl paths into dataset_info.json.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing jsonl/csv/json outputs.")
    return parser.parse_args()


def row_case_key(row: dict) -> str:
    return str(row.get("group_id") or row.get("case_id") or row.get("id"))


def should_keep_row(row: dict, variant: str) -> bool:
    diagnosis = row.get("diagnosis")
    standard = row.get("standard")
    if standard != "Non-Classic":
        return True

    config = VARIANTS[variant]
    if diagnosis == "Hypoplastic Ventricles":
        return config["keep_hv_nonclassic"]
    if diagnosis == "Atrioventricular Septal Defect":
        return config["keep_avsd_nonclassic"]
    return True


def load_split_rows(source_dir: Path, split: str) -> list[dict]:
    rows = []
    with (source_dir / f"{split}.jsonl").open("r", encoding="utf-8") as f:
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


def write_csv(path: Path, fieldnames: list[str], rows: list[dict], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_leakage(split_rows: dict[str, list[dict]]) -> dict:
    group_sets = {}
    for split, rows in split_rows.items():
        group_sets[split] = {row_case_key(row) for row in rows}

    train_test = sorted(group_sets["train"] & group_sets["test"])
    train_ood = sorted(group_sets["train"] & group_sets["ood"])
    test_ood = sorted(group_sets["test"] & group_sets["ood"])
    return {
        "train_test_overlap_count": len(train_test),
        "train_ood_overlap_count": len(train_ood),
        "test_ood_overlap_count": len(test_ood),
        "has_leakage": bool(train_test or train_ood or test_ood),
    }


def build_variant_summary(source_dir: Path, variant_dir: Path, variant: str, split_rows: dict[str, list[dict]]) -> dict:
    summary = {
        "variant": variant,
        "source_dir": str(source_dir),
        "output_dir": str(variant_dir),
        "rule": VARIANTS[variant],
        "split_sizes": {split: len(split_rows[split]) for split in SPLITS},
        "class_counts": {},
        "hospital_counts": {},
        "leakage": compute_leakage(split_rows),
    }
    for split in SPLITS:
        rows = split_rows[split]
        class_counter = Counter(row["diagnosis"] for row in rows)
        hospital_counter = Counter(row["hospital"] for row in rows)
        summary["class_counts"][split] = {label: class_counter.get(label, 0) for label in LABELS}
        summary["hospital_counts"][split] = dict(sorted(hospital_counter.items()))
    return summary


def register_dataset_info(dataset_info_path: Path, output_root: Path, variants: list[str]) -> None:
    dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
    for variant in variants:
        variant_dir = output_root / variant
        for split in SPLITS:
            key = f"chd_nonclassic_ablation_normal1500_{variant}_{split}"
            dataset_info[key] = {
                "file_name": str(variant_dir / f"{split}.jsonl"),
                **DATASET_TAGS,
            }

    dataset_info_path.write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    source_rows = {split: load_split_rows(source_dir, split) for split in SPLITS}
    all_variant_summaries = []

    for variant in args.variants:
        variant_dir = output_root / variant
        variant_dir.mkdir(parents=True, exist_ok=True)

        split_rows = {}
        for split in SPLITS:
            filtered_rows = [row for row in source_rows[split] if should_keep_row(row, variant)]
            split_rows[split] = filtered_rows
            write_jsonl(variant_dir / f"{split}.jsonl", filtered_rows, args.overwrite)

        by_class, by_hospital, by_hospital_class = build_distribution_tables(split_rows)
        write_csv(
            variant_dir / "distribution_by_class.csv",
            ["split", "diagnosis", "sample_count", "case_count"],
            by_class,
            args.overwrite,
        )
        write_csv(
            variant_dir / "distribution_by_hospital.csv",
            ["split", "hospital", "sample_count", "case_count"],
            by_hospital,
            args.overwrite,
        )
        write_csv(
            variant_dir / "distribution_by_hospital_class.csv",
            ["split", "hospital", "diagnosis", "sample_count", "case_count"],
            by_hospital_class,
            args.overwrite,
        )

        summary = build_variant_summary(source_dir, variant_dir, variant, split_rows)
        summary_path = variant_dir / "summary.json"
        if summary_path.exists() and not args.overwrite:
            raise FileExistsError(f"{summary_path} already exists. Use --overwrite to replace it.")
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        all_variant_summaries.append(summary)

    root_summary_path = output_root / "summary_all_variants.json"
    root_summary_path.write_text(json.dumps(all_variant_summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.register_dataset_info:
        register_dataset_info(Path(args.dataset_info_path), output_root, args.variants)

    print(json.dumps(all_variant_summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
