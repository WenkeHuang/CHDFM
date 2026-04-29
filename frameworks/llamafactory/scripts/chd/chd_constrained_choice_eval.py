#!/usr/bin/env python3
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


DEFAULT_LABELS = [
    "Normal",
    "Functional Single Ventricle",
    "Hypoplastic Ventricles",
    "Atrioventricular Septal Defect",
]


def build_candidates(tokenizer, labels):
    candidates = []
    for label in labels:
        for text in (label, f" {label}", f"\n{label}"):
            token_ids = tokenizer(text, add_special_tokens=False).input_ids
            if token_ids and token_ids not in candidates:
                candidates.append(token_ids)
    return candidates


def canonicalize_prediction(prediction: str, labels):
    if prediction is None:
        return ""

    pred = " ".join(str(prediction).split()).strip()
    if not pred:
        return ""

    lower_to_label = {label.lower(): label for label in labels}
    pred_lower = pred.lower()
    if pred_lower in lower_to_label:
        return lower_to_label[pred_lower]

    matched = [label for label in labels if label.lower() in pred_lower or pred_lower in label.lower()]
    if len(matched) == 1:
        return matched[0]

    return pred


def parse_args():
    parser = argparse.ArgumentParser(
        description="Constrained 4-class CHD evaluation with prefix-allowed-token decoding."
    )
    parser.add_argument("--model-path", required=True, help="Checkpoint path.")
    parser.add_argument("--test-jsonl", required=True, help="Path to test jsonl (sharegpt format).")
    parser.add_argument("--output-dir", required=True, help="Directory to save predictions and metrics.")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=DEFAULT_LABELS,
        help="Allowed labels. Default is 4-class CHD labels.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on number of test samples for smoke testing.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="Print progress every N samples.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    labels = args.labels
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_predictions = output_dir / "generated_predictions.jsonl"
    out_metrics = output_dir / "metrics.json"

    print(f"Loading model from {args.model_path}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=model_dtype,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    eos_token_id = tokenizer.eos_token_id

    candidates = build_candidates(tokenizer, labels)
    max_new_tokens = max(len(seq) for seq in candidates) + 2

    rows = []
    with open(args.test_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if args.max_samples is not None and len(rows) >= args.max_samples:
                break

    total = len(rows)
    print(f"Loaded {total} samples", flush=True)

    per_class_total = Counter()
    per_class_correct = Counter()
    pred_counter = Counter()
    unknown_pred = 0
    correct = 0

    start_time = time.time()
    with open(out_predictions, "w", encoding="utf-8") as wf:
        for i, example in enumerate(rows):
            gt = example["messages"][1]["content"].strip()
            question = example["messages"][0]["content"].replace("<image>", "").strip()
            image_path = example["images"][0]
            image = Image.open(image_path).convert("RGB")

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            prompt_text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = processor(
                text=[prompt_text],
                images=[image],
                padding=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            prompt_len = inputs["input_ids"].shape[1]

            def prefix_allowed_tokens_fn(batch_id, input_ids):
                generated = input_ids[prompt_len:].tolist()
                allowed = set()

                for seq in candidates:
                    if len(generated) <= len(seq) and seq[: len(generated)] == generated:
                        if len(generated) < len(seq):
                            allowed.add(seq[len(generated)])
                        else:
                            allowed.add(eos_token_id)

                if not allowed:
                    allowed = {seq[0] for seq in candidates if len(seq) > 0}
                return list(allowed)

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                )

            generated_ids = output_ids[0][prompt_len:]
            raw_pred = tokenizer.decode(generated_ids, skip_special_tokens=True)
            pred = canonicalize_prediction(raw_pred, labels)

            if pred not in labels:
                unknown_pred += 1
            pred_counter[pred] += 1

            per_class_total[gt] += 1
            if pred == gt:
                correct += 1
                per_class_correct[gt] += 1

            wf.write(
                json.dumps(
                    {
                        "index": i,
                        "prompt": question,
                        "image_path": image_path,
                        "predict": pred,
                        "label": gt,
                        "raw_predict": raw_pred,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

            if (i + 1) % args.progress_every == 0 or (i + 1) == total:
                elapsed = time.time() - start_time
                speed = (i + 1) / elapsed if elapsed > 0 else 0.0
                print(f"Progress {i + 1}/{total} ({speed:.2f} samples/s)", flush=True)

    accuracy = correct / total if total else 0.0
    per_class = {}
    for label in labels:
        n = per_class_total[label]
        c = per_class_correct[label]
        per_class[label] = {
            "total": int(n),
            "correct": int(c),
            "recall": (c / n) if n else 0.0,
        }

    confusion = defaultdict(dict)
    for label in labels:
        for pred_label in labels:
            confusion[label][pred_label] = 0

    with open(out_predictions, "r", encoding="utf-8") as rf:
        for line in rf:
            row = json.loads(line)
            gt = row["label"]
            pred = row["predict"]
            if gt in confusion and pred in confusion[gt]:
                confusion[gt][pred] += 1

    metrics = {
        "num_samples": total,
        "labels": labels,
        "accuracy": accuracy,
        "correct": int(correct),
        "unknown_pred": int(unknown_pred),
        "pred_counter": dict(pred_counter),
        "per_class": per_class,
        "confusion_matrix": dict(confusion),
        "elapsed_sec": time.time() - start_time,
    }

    out_metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved predictions to: {out_predictions}")
    print(f"Saved metrics to: {out_metrics}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
