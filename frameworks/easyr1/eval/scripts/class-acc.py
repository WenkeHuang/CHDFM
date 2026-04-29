import json
import re
from collections import Counter

LABELS = [
    "Normal",
    "Functional Single Ventricle",
    "Hypoplastic Ventricles",
    "Atrioventricular Septal Defect",
]

ALIAS = {
    "FSV": "Functional Single Ventricle",
    "HV": "Hypoplastic Ventricles",
    "AVSD": "Atrioventricular Septal Defect",
    "NORMAL": "Normal",
}

def normalize_answer(ans: str) -> str:
    if ans is None:
        return ""
    ans = str(ans).strip()

    # LaTeX escapes like "Functional\ Single\ Ventricle"
    ans = ans.replace(r"\ ", " ")
    ans = re.sub(r"\s+", " ", ans).strip()

    key = ans.upper()
    return ALIAS.get(key, ans)

# --- Extractors ---
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{\s*(.*?)\s*\}", re.IGNORECASE | re.DOTALL)

def extract_pred_label(pred_text: str) -> str:
    """
    Extract prediction label from:
      1) <answer>...</answer>
      2) \\boxed{...}
    """
    if not pred_text:
        return ""

    # 1) <answer>...</answer>
    m = ANSWER_RE.search(pred_text)
    if m:
        return normalize_answer(m.group(1))

    # 2) \boxed{...}
    m = BOXED_RE.search(pred_text)
    if m:
        return normalize_answer(m.group(1))

    return ""

def per_class_acc_and_confusion(path: str, name: str = "", topk: int = 3):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    conf = {gt: Counter() for gt in LABELS}
    total_gt = Counter()

    missing_gt = 0
    missing_pred = 0
    unknown_gt = 0
    unknown_pred = 0

    for r in data.get("results", []):
        gt = normalize_answer(r.get("answer", ""))          # GT is plain answer
        pred = extract_pred_label(r.get("prediction", ""))  # pred extracted from prediction text

        if not gt:
            missing_gt += 1
            continue
        if not pred:
            missing_pred += 1
            continue

        if gt not in LABELS:
            unknown_gt += 1
            continue

        if pred not in LABELS:
            unknown_pred += 1
            pred = "__UNKNOWN__"

        conf[gt][pred] += 1
        total_gt[gt] += 1

    header = f"[{name}] " if name else ""
    print("\n" + "=" * 90)
    print(f"{header}{path}")
    print("=" * 90)

    cols = LABELS + ["__UNKNOWN__"]
    col_width = max(10, max(len(c) for c in cols) + 2)

    print("\nConfusion matrix (rows=GT, cols=Pred) [counts]:")
    print("".ljust(col_width) + "".join(c[:col_width-1].ljust(col_width) for c in cols))
    for gt in LABELS:
        row = gt[:col_width-1].ljust(col_width)
        for pred in cols:
            row += str(conf[gt][pred]).ljust(col_width)
        print(row)

    print("\nPer-class accuracy and top mispredictions:")
    for gt in LABELS:
        n = total_gt[gt]
        if n == 0:
            print(f"- {gt}: total=0")
            continue

        correct = conf[gt][gt]
        acc = correct / n

        wrong = conf[gt].copy()
        wrong.pop(gt, None)
        top_wrong = wrong.most_common(topk)

        print(f"- {gt}: acc={acc:.4f} (correct={correct}, total={n})")
        if top_wrong:
            for pred, cnt in top_wrong:
                print(f"    -> {pred}: {cnt} ({cnt/n:.2%})")
        else:
            print("    -> (no mistakes)")

    total_all = sum(total_gt.values())
    correct_all = sum(conf[gt][gt] for gt in LABELS)
    micro = correct_all / total_all if total_all else float("nan")

    per_class_acc = []
    for gt in LABELS:
        n = total_gt[gt]
        if n:
            per_class_acc.append(conf[gt][gt] / n)
    macro = sum(per_class_acc) / len(per_class_acc) if per_class_acc else float("nan")

    print(f"\nMicro acc ={micro:.4f} (correct={correct_all}, total={total_all})")
    print(f"Macro acc ={macro:.4f} (avg over {len(per_class_acc)}/{len(LABELS)} classes)")
    print(f"Missing GT: {missing_gt}, Missing Pred: {missing_pred}")
    print(f"Unknown GT (ignored): {unknown_gt}, Unknown Pred bucketed: {unknown_pred}")

if __name__ == "__main__":
    # baseline
    # per_class_acc_and_confusion(
    #     "${CHDFM_REPO_ROOT}/frameworks/easyr1/results/Qwen3-VL-4B-Instruct_8_grpo_chd_classic_purify/chd.json",
    #     name="GRPO (8) baseline",
    #     topk=3,
    # )
    per_class_acc_and_confusion(
        "${CHDFM_REPO_ROOT}/frameworks/easyr1/results/Qwen3-VL-4B-Instruct_8_grpo_chd_classic_purify/chd.json",
        name="GRPO (8) baseline",
        topk=3,
    )

    # Qwen3-VL-4B-Instruct_8_grpo_chd_classic_purify_v2_136
    per_class_acc_and_confusion(
        "${CHDFM_REPO_ROOT}/frameworks/easyr1/results/Qwen3-VL-4B-Instruct_8_grpo_chd_classic_purify_v2_136/chd.json",
        name="GRPO (8) classic v2-136",
        topk=3,
    )

    # # Qwen3-VL-4B-Instruct_8_grpo_chd_classic_v1-5_118
    # per_class_acc_and_confusion(
    #     "${CHDFM_REPO_ROOT}/frameworks/easyr1/results/Qwen3-VL-4B-Instruct_8_grpo_chd_classic_v1-5_118/chd.json",
    #     name="GRPO (8) classic v1.5-118",
    #     topk=3,
    # )

    # # Qwen3-VL-4B-Instruct_8_grpo_chd_classic_v1_127
    # per_class_acc_and_confusion(
    #     "${CHDFM_REPO_ROOT}/frameworks/easyr1/results/Qwen3-VL-4B-Instruct_8_grpo_chd_classic_v1_127/chd.json",
    #     name="GRPO (8) classic v1-127",
    #     topk=3,
    # )

    # # Qwen3-VL-4B-Instruct_8_grpo_chd_classic_v1-5_127
    # per_class_acc_and_confusion(
    #     "${CHDFM_REPO_ROOT}/frameworks/easyr1/results/Qwen3-VL-4B-Instruct_8_grpo_chd_classic_v1-5_127/chd.json",
    #     name="GRPO (8) classic v1.5-127",
    #     topk=3,
    # )