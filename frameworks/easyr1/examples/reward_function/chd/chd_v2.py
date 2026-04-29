import re
from typing import Any, Dict, List

REWARD_NAME = "chd"
REWARD_TYPE = "batch"

FINE_LABELS = (
    "Normal",
    "Functional Single Ventricle",
    "Atrioventricular Septal Defect",
    "Hypoplastic Ventricles",
)

CHAMBER_LABELS = ("4", "3", "2", "1")
FLOW_NUM_LABELS = ("Two", "Single")
FLOW_PATTERN_LABELS = ("Equal", "Unequal")


# ----------------------------
# Format reward (NO binary)
# ----------------------------
def format_reward(response: str) -> float:
    """
    Required STRICT format (order-sensitive):
      <concept_thinking>...</concept_thinking>
      <chamber_num>4|3|2|1</chamber_num>
      <flow_num>Two|Single</flow_num>
      <flow_pattern>Equal|Unequal</flow_pattern>
      <thinking>...</thinking>
      <answer>Normal|Functional Single Ventricle|
              Atrioventricular Septal Defect|Hypoplastic Ventricles</answer>
    """
    pattern = re.compile(
        r"^\s*"
        r"<concept_thinking>.*?</concept_thinking>\s*"
        r"<chamber_num>\s*(4|3|2|1)\s*</chamber_num>\s*"
        r"<flow_num>\s*(Two|Single)\s*</flow_num>\s*"
        r"<flow_pattern>\s*(Equal|Unequal)\s*</flow_pattern>\s*"
        r"<thinking>.*?</thinking>\s*"
        r"<answer>\s*("
        r"Normal|Functional Single Ventricle|"
        r"Atrioventricular Septal Defect|Hypoplastic Ventricles"
        r")\s*</answer>\s*$",
        re.DOTALL | re.IGNORECASE,
    )
    return 1.0 if pattern.fullmatch(response) else 0.0


# ----------------------------
# Extraction utilities
# ----------------------------
def _extract_tag(response: str, tag: str) -> str:
    m = re.search(
        rf"<{tag}>\s*(.*?)\s*</{tag}>",
        response,
        re.IGNORECASE | re.DOTALL,
    )
    return m.group(1).strip() if m else ""


def extract_fine_label(response: str) -> str:
    v = _extract_tag(response, "answer").strip()
    v_low = v.lower()
    allowed = {x.lower() for x in FINE_LABELS}
    return v_low if v_low in allowed else ""


def extract_chamber_num(response: str) -> str:
    v = _extract_tag(response, "chamber_num").strip()
    return v if v in CHAMBER_LABELS else ""


def extract_flow_num(response: str) -> str:
    v = _extract_tag(response, "flow_num").strip()
    return v if v in FLOW_NUM_LABELS else ""


def extract_flow_pattern(response: str) -> str:
    v = _extract_tag(response, "flow_pattern").strip()
    return v if v in FLOW_PATTERN_LABELS else ""


# ----------------------------
# Accuracy rewards
# ----------------------------
def fine_accuracy_reward(response: str, ground_truth: str) -> float:
    pred = extract_fine_label(response)
    gt = str(ground_truth).lower().strip()
    return 1.0 if pred and (pred == gt) else 0.0


def chamber_num_reward_distance(response: str, chamber_num_ground_truth: str) -> float:
    pred = extract_chamber_num(response)
    if not pred:
        return 0.0

    try:
        p = int(str(pred).strip())
        g = int(str(chamber_num_ground_truth).strip())
    except ValueError:
        return 0.0

    # label set: {4,3,2,1} -> max distance = 3
    d = abs(p - g)
    return max(0.0, 1.0 - d / 3.0)


def flow_num_reward(response: str, flow_num_ground_truth: str) -> float:
    pred = extract_flow_num(response)
    gt = str(flow_num_ground_truth).strip()

    # if gt_raw == "2":
    #     gt = "Two"
    # elif gt_raw == "1":
    #     gt = "Single"
    # else:
    #     gt = gt_raw  # already "Two"/"Single"

    return 1.0 if pred and (pred == gt) else 0.0


def flow_pattern_reward(response: str, flow_pattern_truth: str) -> float:
    pred = extract_flow_pattern(response)
    gt = str(flow_pattern_truth).strip()
    return 1.0 if pred and (pred == gt) else 0.0


# ----------------------------
# Overall score (NO binary)
# ----------------------------
def compute_score(
    reward_inputs: List[Dict[str, Any]],
    format_weight: float = 0.10,
    concept_weight: float = 0.30,
    fine_weight: float = 0.60,
) -> List[Dict[str, float]]:
    """
    overall = format + concepts + fine
    concept_score = (chamber + flow_num + flow_pattern) / 3
    """
    total = format_weight + concept_weight + fine_weight
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0, got {total}")

    scores: List[Dict[str, float]] = []

    for ri in reward_inputs:
        response = ri["response"]
        gt = ri["ground_truth"]

        chamber_gt = ri["chamber_num_ground_truth"]
        flow_num_gt = ri["flow_num_ground_truth"]
        flow_pattern_gt = ri["flow_pattern_truth"]

        f_score = format_reward(response)

        c1 = chamber_num_reward_distance(response, chamber_gt)
        c2 = flow_num_reward(response, flow_num_gt)
        c3 = flow_pattern_reward(response, flow_pattern_gt)
        concept_score = (c1 + c2 + c3) / 3.0

        a_score = fine_accuracy_reward(response, gt)

        overall = (
            format_weight * f_score
            + concept_weight * concept_score
            + fine_weight * a_score
        )

        scores.append(
            {
                "overall": overall,
                "format": f_score,
                "concept": concept_score,
                "chamber_num": c1,
                "flow_num": c2,
                "flow_pattern": c3,
                "accuracy": a_score,
            }
        )

    return scores


# ----------------------------
# Presets
# ----------------------------
def compute_score_136(reward_inputs: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    return compute_score(
        reward_inputs,
        format_weight=0.10,
        concept_weight=0.30,
        fine_weight=0.60,
    )


def compute_score_118(reward_inputs: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    return compute_score(
        reward_inputs,
        format_weight=0.10,
        concept_weight=0.10,
        fine_weight=0.80,
    )