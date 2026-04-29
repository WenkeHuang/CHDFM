import json
import re
from collections import defaultdict
from typing import Optional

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
    return ALIAS.get(ans.upper(), ans)

def extract_tag(text: str, tag: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    m = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None

def gt_to_binary(gt: str) -> str:
    return "Normal" if gt == "Normal" else "Abnormal"

def evaluate_two_stage(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = data.get("results", [])

    # ---------- 一级 ----------
    bin_total = 0
    bin_correct = 0

    # ---------- 二级 ----------
    stage2_total_all = 0      # 端到端
    stage2_correct_all = 0

    stage2_total_cond = 0     # 条件二级（最重要）
    stage2_correct_cond = 0

    # ---------- 诊断用统计 ----------
    gate_abnormal = 0         # Pred_binary = Abnormal
    gt_abnormal = 0           # GT abnormal
    gate_miss = 0             # GT abnormal but Pred_binary = Normal

    for r in rows:
        gt = normalize_answer(r.get("answer", ""))
        if gt not in LABELS:
            continue

        pred_text = r.get("prediction", "")
        pred_binary = extract_tag(pred_text, "binary_answer")
        pred_answer = extract_tag(pred_text, "answer")

        if pred_binary is None or pred_answer is None:
            continue

        pred_binary = pred_binary.strip()
        pred_answer = normalize_answer(pred_answer)

        # ===== 一级 =====
        gt_binary = gt_to_binary(gt)
        bin_total += 1
        if pred_binary == gt_binary:
            bin_correct += 1

        # ===== 二级（端到端）=====
        stage2_total_all += 1
        if pred_answer == gt:
            stage2_correct_all += 1

        # ===== 二级（条件）=====
        if gt_binary == "Abnormal":
            gt_abnormal += 1
            if pred_binary == "Abnormal":
                gate_abnormal += 1
                stage2_total_cond += 1
                if pred_answer == gt:
                    stage2_correct_cond += 1
            else:
                gate_miss += 1

    print(f"\n=== Evaluation: {path} ===")

    print("\n[Stage-1] Binary classification")
    print(f"Acc = {bin_correct / bin_total:.4f} ({bin_correct}/{bin_total})")

    print("\n[Stage-2-A] End-to-end disease accuracy")
    print(f"Acc = {stage2_correct_all / stage2_total_all:.4f} "
          f"({stage2_correct_all}/{stage2_total_all})")

    print("\n[Stage-2-B] Conditional disease accuracy (GT abnormal & Pred abnormal)")
    if stage2_total_cond > 0:
        print(f"Acc = {stage2_correct_cond / stage2_total_cond:.4f} "
              f"({stage2_correct_cond}/{stage2_total_cond})")
    else:
        print("Acc = NaN (no samples entered stage-2)")

    print("\n[Binary gating diagnostics]")
    print(f"GT abnormal samples        : {gt_abnormal}")
    print(f"Predicted abnormal (gate)  : {gate_abnormal}")
    print(f"Missed abnormal (gate miss): {gate_miss} "
          f"({gate_miss / gt_abnormal:.4f})")

if __name__ == "__main__":
    # evaluate_two_stage("${CHDFM_REPO_ROOT}/frameworks/easyr1/results/Qwen3-VL-4B-Instruct/chd.json")
    # evaluate_two_stage("${CHDFM_REPO_ROOT}/frameworks/easyr1/results/Qwen3-VL-4B-Instruct_8_grpo/chd.json")
    evaluate_two_stage("${CHDFM_REPO_ROOT}/frameworks/easyr1/results/Qwen3-VL-4B-Instruct_8_grpo_chd_v1_118/chd.json")