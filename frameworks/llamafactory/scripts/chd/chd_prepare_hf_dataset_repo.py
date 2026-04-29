#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path


PROMPT_TEXT = (
    "<image>Which heart disease best describe the echocardiography image? "
    "Answer the question using one heart disease category: Normal, Functional Single Ventricle, "
    "Hypoplastic Ventricles, Atrioventricular Septal Defect."
)

METADATA_FILES = (
    "summary.json",
    "distribution_by_class.csv",
    "distribution_by_hospital.csv",
    "distribution_by_hospital_class.csv",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare a Hugging Face dataset repo folder for a CHD SFT split."
    )
    parser.add_argument("--source-dir", required=True, help="Directory containing train/test/ood jsonl files.")
    parser.add_argument("--output-dir", required=True, help="Directory to write the upload-ready dataset repo.")
    parser.add_argument(
        "--raw-root",
        default="${CHDFM_DATA_ROOT}",
        help="Root used to convert absolute image paths into repo-relative media paths.",
    )
    parser.add_argument(
        "--repo-id",
        default="WilliamHuang91/chd3k_hv_nonclassic_only_purify",
        help="Target Hugging Face dataset repo id for README metadata.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Annotate the generated README as intended for a private repo.",
    )
    return parser.parse_args()


def copy_file(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def repo_media_path(image_path: Path, raw_root: Path) -> Path:
    try:
        rel = image_path.relative_to(raw_root)
    except ValueError:
        rel = Path("external") / image_path.name
    return Path("media") / rel


def rewrite_split(split: str, source_dir: Path, output_dir: Path, raw_root: Path, media_manifest: dict):
    src_jsonl = source_dir / f"{split}.jsonl"
    dst_jsonl = output_dir / f"{split}.jsonl"
    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)

    rows = 0
    with src_jsonl.open("r", encoding="utf-8") as src_f, dst_jsonl.open("w", encoding="utf-8") as dst_f:
        for line in src_f:
            item = json.loads(line)
            new_images = []
            for image in item.get("images", []):
                image_path = Path(image)
                media_rel = repo_media_path(image_path, raw_root)
                media_dst = output_dir / media_rel
                if not media_dst.exists():
                    media_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(image_path, media_dst)
                    media_manifest[str(media_rel)] = {
                        "source_path": str(image_path),
                        "size_bytes": image_path.stat().st_size,
                    }
                new_images.append(str(media_rel))
            item["images"] = new_images
            dst_f.write(json.dumps(item, ensure_ascii=False) + "\n")
            rows += 1
    return rows


def build_readme(repo_id: str, summary: dict, split_rows: dict, media_manifest: dict, private: bool) -> str:
    class_counts = summary.get("class_counts", {})
    hospital_counts = summary.get("hospital_counts", {})
    rule = summary.get("rule", {})
    leakage = summary.get("leakage", {})
    visibility = "private" if private else "public"

    total_bytes = sum(item["size_bytes"] for item in media_manifest.values())
    total_gib = total_bytes / 1024 / 1024 / 1024

    lines = [
        "---",
        "configs:",
        "- config_name: default",
        "  data_files:",
        "  - split: train",
        "    path: train.jsonl",
        "  - split: test",
        "    path: test.jsonl",
        "  - split: ood",
        "    path: ood.jsonl",
        "language:",
        "- en",
        "task_categories:",
        "- image-classification",
        "tags:",
        "- echocardiography",
        "- congenital-heart-disease",
        "- qwen3-vl",
        "- sft",
        "---",
        "",
        f"# {repo_id}",
        "",
        "Selected CHD SFT dataset version exported for Hugging Face dataset hosting.",
        "",
        "## Snapshot",
        "",
        f"- Variant: `{summary.get('variant', 'unknown')}`",
        f"- Visibility intent: `{visibility}`",
        f"- Source dataset: `{summary.get('source_dir', 'unknown')}`",
        f"- Rule: `keep_hv_nonclassic={rule.get('keep_hv_nonclassic')}`, `keep_avsd_nonclassic={rule.get('keep_avsd_nonclassic')}`",
        f"- Splits: train {split_rows.get('train', 0)}, test {split_rows.get('test', 0)}, ood {split_rows.get('ood', 0)}",
        f"- Unique images: {len(media_manifest)}",
        f"- Media size: {total_gib:.3f} GiB",
        f"- Leakage check: `has_leakage={leakage.get('has_leakage')}`",
        "",
        "## Prompt",
        "",
        f"`{PROMPT_TEXT}`",
        "",
        "## Labels",
        "",
        "- `Normal`",
        "- `Functional Single Ventricle`",
        "- `Hypoplastic Ventricles`",
        "- `Atrioventricular Septal Defect`",
        "",
        "## Files",
        "",
        "- `train.jsonl`",
        "- `test.jsonl`",
        "- `ood.jsonl`",
        "- `summary.json`",
        "- `distribution_by_class.csv`",
        "- `distribution_by_hospital.csv`",
        "- `distribution_by_hospital_class.csv`",
        "- `media/`",
        "",
        "## Split Class Counts",
        "",
        "```json",
        json.dumps(class_counts, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Split Hospital Counts",
        "",
        "```json",
        json.dumps(hospital_counts, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Notes",
        "",
        "- JSONL `images` fields were rewritten from local absolute paths to repo-relative `media/...` paths.",
        "- `ood` is the filtered out-of-distribution split used in the same ablation workflow.",
        "- This export matches the selected SFT data policy: keep HV non-classic, drop AVSD non-classic.",
    ]
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    source_dir = Path(args.source_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    raw_root = Path(args.raw_root).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    with (source_dir / "summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)

    media_manifest = {}
    split_rows = {}
    for split in ("train", "test", "ood"):
        split_rows[split] = rewrite_split(split, source_dir, output_dir, raw_root, media_manifest)

    for name in METADATA_FILES:
        copy_file(source_dir / name, output_dir / name)

    manifest = {
        "repo_id": args.repo_id,
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "raw_root": str(raw_root),
        "split_rows": split_rows,
        "unique_images": len(media_manifest),
        "media_files": media_manifest,
    }
    with (output_dir / "export_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    readme = build_readme(args.repo_id, summary, split_rows, media_manifest, args.private)
    with (output_dir / "README.md").open("w", encoding="utf-8") as f:
        f.write(readme)

    upload_cmd = (
        f"hf upload-large-folder {args.repo_id} {output_dir} "
        f"--repo-type dataset {'--private ' if args.private else ''}--num-workers 8"
    )
    with (output_dir / "UPLOAD_COMMAND.txt").open("w", encoding="utf-8") as f:
        f.write(upload_cmd.strip() + "\n")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Prepared upload-ready dataset at: {output_dir}")
    print(f"Suggested upload command: {upload_cmd.strip()}")


if __name__ == "__main__":
    main()
