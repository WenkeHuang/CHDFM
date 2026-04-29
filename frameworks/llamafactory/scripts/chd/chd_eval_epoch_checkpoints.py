#!/usr/bin/env python3
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_PYTHON = "${CHDFM_LLAMAFACTORY_PYTHON:-python}"
SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_SCRIPT = SCRIPT_DIR / "chd_constrained_choice_eval.py"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate per-epoch CHD checkpoints and delete them afterwards.")
    parser.add_argument("--train-output-dir", required=True, help="Training output dir containing checkpoint-*.")
    parser.add_argument("--test-jsonl", required=True, help="Test jsonl for constrained eval.")
    parser.add_argument("--ood-jsonl", default=None, help="Optional OOD jsonl for constrained eval.")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--delete-checkpoints", action="store_true", help="Delete epoch checkpoints after eval.")
    return parser.parse_args()


def get_python_bin():
    return DEFAULT_PYTHON


def step_to_epoch(train_output_dir: Path):
    trainer_state_path = train_output_dir / "trainer_state.json"
    if not trainer_state_path.exists():
        return {}

    with open(trainer_state_path, "r", encoding="utf-8") as f:
        state = json.load(f)

    mapping = {}
    for row in state.get("log_history", []):
        if "eval_loss" not in row:
            continue
        step = row.get("step")
        epoch = row.get("epoch")
        if step is None or epoch is None:
            continue
        mapping[int(step)] = epoch
    return mapping


def run_cmd(cmd):
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(SCRIPT_DIR.parent),
    )
    for line in process.stdout:
        sys.stdout.write(line)
    return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, cmd)


def run_split_eval(checkpoint_dir: Path, jsonl_path: str, output_dir: Path, progress_every: int) -> dict:
    metrics_path = output_dir / "metrics.json"
    if not metrics_path.exists():
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        run_cmd(
            [
                get_python_bin(),
                str(EVAL_SCRIPT),
                "--model-path",
                str(checkpoint_dir),
                "--test-jsonl",
                jsonl_path,
                "--output-dir",
                str(output_dir),
                "--progress-every",
                str(progress_every),
            ]
        )

    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    args = parse_args()
    train_output_dir = Path(args.train_output_dir)
    epoch_eval_root = train_output_dir / "epoch_eval"
    epoch_eval_root.mkdir(parents=True, exist_ok=True)

    checkpoints = sorted(
        train_output_dir.glob("checkpoint-*"),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    step_epoch_map = step_to_epoch(train_output_dir)
    summary = []

    for index, ckpt_dir in enumerate(checkpoints, start=1):
        step = int(ckpt_dir.name.split("-")[-1])
        epoch_value = step_epoch_map.get(step, index)
        if isinstance(epoch_value, float) and float(epoch_value).is_integer():
            epoch_name = f"epoch_{int(epoch_value):02d}"
        else:
            epoch_name = f"step_{step}"

        test_output_dir = epoch_eval_root / "test" / epoch_name
        test_metrics = run_split_eval(ckpt_dir, args.test_jsonl, test_output_dir, args.progress_every)

        row = {
            "epoch": epoch_value,
            "step": step,
            "checkpoint_dir": str(ckpt_dir),
            "test_metrics_path": str(test_output_dir / "metrics.json"),
            "test_accuracy": test_metrics["accuracy"],
            "test_hv_recall": test_metrics["per_class"]["Hypoplastic Ventricles"]["recall"],
            "test_avsd_recall": test_metrics["per_class"]["Atrioventricular Septal Defect"]["recall"],
        }

        if args.ood_jsonl:
            ood_output_dir = epoch_eval_root / "ood" / epoch_name
            ood_metrics = run_split_eval(ckpt_dir, args.ood_jsonl, ood_output_dir, args.progress_every)
            row.update(
                {
                    "ood_metrics_path": str(ood_output_dir / "metrics.json"),
                    "ood_accuracy": ood_metrics["accuracy"],
                    "ood_hv_recall": ood_metrics["per_class"]["Hypoplastic Ventricles"]["recall"],
                    "ood_avsd_recall": ood_metrics["per_class"]["Atrioventricular Septal Defect"]["recall"],
                }
            )

        summary.append(row)

        if args.delete_checkpoints and ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)

    summary_path = epoch_eval_root / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved epoch summary to: {summary_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
