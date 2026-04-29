#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


PROMPT_TEXT = (
    "<image>Which heart disease best describe the echocardiography image? "
    "Answer the question using one heart disease category: Normal, Functional Single Ventricle, "
    "Hypoplastic Ventricles, Atrioventricular Septal Defect."
)

KEEP_FIELDS = [
    "id",
    "case_id",
    "group_id",
    "hospital",
    "hospital_id",
    "binary_diagnosis",
    "diagnosis",
    "chamber_num",
    "flow_num",
    "flow_pattern",
    "standard",
    "source",
    "stage",
]


def convert_row(row: dict) -> dict:
    converted = {field: row[field] for field in KEEP_FIELDS if field in row}
    converted["messages"] = [
        {"role": "user", "content": PROMPT_TEXT},
        {"role": "assistant", "content": str(row["diagnosis"]).strip()},
    ]
    converted["images"] = [str(row["image"]).strip()]
    return converted


def convert_jsonl(input_path: Path, output_path: Path) -> int:
    count = 0
    with input_path.open("r", encoding="utf-8") as rf, output_path.open("w", encoding="utf-8") as wf:
        for line in rf:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            wf.write(json.dumps(convert_row(row), ensure_ascii=False) + "\n")
            count += 1
    return count


def parse_args():
    parser = argparse.ArgumentParser(description="Convert raw CHD jsonl dataset into LLaMA-Factory SFT sharegpt format.")
    parser.add_argument(
        "--input-dir",
        default="${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_hospital_balanced_70_30",
        help="Directory containing raw train/test/ood jsonl files.",
    )
    parser.add_argument(
        "--output-dir",
        default="${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_hospital_balanced_70_30_sft",
        help="Directory to save converted sharegpt jsonl files.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for split in ("train", "test", "ood"):
        input_path = input_dir / f"{split}.jsonl"
        if not input_path.exists():
            continue

        output_path = output_dir / f"{split}.jsonl"
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(f"{output_path} already exists. Use --overwrite to replace it.")

        summary[split] = {
            "input": str(input_path),
            "output": str(output_path),
            "num_rows": convert_jsonl(input_path, output_path),
        }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
