#!/usr/bin/env python3
import argparse
import json
import os
import shutil
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value, load_from_disk
from huggingface_hub import HfApi


PROMPT_TEXT = (
    "<image>Which heart disease best describe the echocardiography image? "
    "Answer the question using one heart disease category: Normal, Functional Single Ventricle, "
    "Hypoplastic Ventricles, Atrioventricular Septal Defect."
)


def normalize_flow_num(value: str) -> str:
    value = str(value).strip()
    if value.lower() == "two":
        return "Two"
    if value.lower() == "single":
        return "Single"
    return value


def parse_args():
    parser = argparse.ArgumentParser(description="Convert CHD jsonl splits to RL-style HF dataset and upload.")
    parser.add_argument("--src-dir", required=True, help="Directory containing train.jsonl/test.jsonl/ood.jsonl.")
    parser.add_argument("--out-hf-dir", required=True, help="Output save_to_disk directory.")
    parser.add_argument("--out-parquet-dir", required=True, help="Output parquet directory.")
    parser.add_argument("--repo-id", required=True, help="Hugging Face dataset repo id.")
    parser.add_argument("--upload", action="store_true", help="Upload to Hugging Face Hub.")
    parser.add_argument("--private", action="store_true", help="Upload as private dataset.")
    parser.add_argument("--prompt-text", default=PROMPT_TEXT, help="Prompt text to store in `problem`.")
    parser.add_argument(
        "--clear-repo",
        action="store_true",
        help="Delete existing repo files before upload so only RL-style artifacts remain.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="HF token. If omitted, use cached auth. Run with `env -u HF_TOKEN` if env token is invalid.",
    )
    return parser.parse_args()


def read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def convert_rows(rows, split: str, prompt_text: str):
    converted = []
    for ex in rows:
        image_path = ex["images"][0]
        converted.append(
            {
                "images": [{"bytes": read_bytes(image_path), "path": None}],
                "problem": prompt_text,
                "binary_answer": str(ex.get("binary_diagnosis", "")).strip(),
                "answer": str(ex.get("diagnosis", "")).strip(),
                "chamber_num": str(ex.get("chamber_num", "")).strip(),
                "flow_num": normalize_flow_num(ex.get("flow_num", "")),
                "flow_pattern": str(ex.get("flow_pattern", "")).strip(),
                "sample_id": str(ex.get("id", "")).strip(),
                "case_id": str(ex.get("case_id", "")).strip(),
                "group_id": str(ex.get("group_id", "")).strip(),
                "hospital": str(ex.get("hospital", "")).strip(),
                "hospital_id": str(ex.get("hospital_id", "")).strip(),
                "device": str(ex.get("device", "")).strip(),
                "standard": str(ex.get("standard", "")).strip(),
                "source": str(ex.get("source", "")).strip(),
                "split": split,
            }
        )
    return converted


def build_features():
    return Features(
        {
            "images": Sequence(HFImage(decode=False)),
            "problem": Value("string"),
            "binary_answer": Value("string"),
            "answer": Value("string"),
            "chamber_num": Value("string"),
            "flow_num": Value("string"),
            "flow_pattern": Value("string"),
            "sample_id": Value("string"),
            "case_id": Value("string"),
            "group_id": Value("string"),
            "hospital": Value("string"),
            "hospital_id": Value("string"),
            "device": Value("string"),
            "standard": Value("string"),
            "source": Value("string"),
            "split": Value("string"),
        }
    )


def build_rl_dataset(src_dir: Path, out_dir: Path, prompt_text: str) -> DatasetDict:
    split_names = ["train", "test", "ood"]
    splits = {}
    features = build_features()

    for split in split_names:
        rows = load_jsonl(src_dir / f"{split}.jsonl")
        ds = Dataset.from_list(convert_rows(rows, split, prompt_text))
        splits[split] = ds.cast(features)

    ds_dict = DatasetDict(splits)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(out_dir))

    print("[OK] Saved RL-style dataset to:", out_dir)
    print(ds_dict)
    print("Example:", ds_dict["train"][0])
    return ds_dict


def export_parquet(ds: DatasetDict, out_dir: Path):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split, split_ds in ds.items():
        out_path = out_dir / f"{split}.parquet"
        split_ds.to_parquet(str(out_path))
        print("[OK] Parquet saved:", out_path)


def delete_existing_repo_files(api: HfApi, repo_id: str, token: str | None):
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", token=token)
    if not files:
        return

    chunk_size = 500
    for start in range(0, len(files), chunk_size):
        chunk = files[start : start + chunk_size]
        api.delete_files(
            repo_id=repo_id,
            repo_type="dataset",
            token=token,
            delete_patterns=chunk,
            commit_message=f"Remove previous non-RL artifacts ({start + 1}-{start + len(chunk)})",
        )
        print(f"[OK] Deleted {len(chunk)} existing repo files.")


def upload_to_hub(ds: DatasetDict, repo_id: str, token: str | None, private: bool, clear_repo: bool):
    api = HfApi()
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
        token=token,
    )
    print("[OK] Repo ready:", repo_id)

    if clear_repo:
        delete_existing_repo_files(api, repo_id, token)

    for split, split_ds in ds.items():
        split_ds.push_to_hub(
            repo_id=repo_id,
            split=split,
            private=private,
            token=token,
        )
        print(f"[OK] Uploaded split `{split}`")

    print("[OK] Uploaded:", f"https://huggingface.co/datasets/{repo_id}")


def main():
    args = parse_args()

    src_dir = Path(args.src_dir).resolve()
    out_hf_dir = Path(args.out_hf_dir).resolve()
    out_parquet_dir = Path(args.out_parquet_dir).resolve()

    ds_new = build_rl_dataset(src_dir, out_hf_dir, args.prompt_text)
    export_parquet(ds_new, out_parquet_dir)

    ds_new = load_from_disk(str(out_hf_dir))
    print("[OK] Reload success. Example images field:", ds_new["train"][0]["images"][0])

    if args.upload:
        upload_to_hub(ds_new, args.repo_id, args.token, args.private, args.clear_repo)


if __name__ == "__main__":
    main()
