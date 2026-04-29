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


def format_reward(response: str) -> float:
    pattern = re.compile(
        r"^\s*"
        r"<concept_thinking>.*?</concept_thinking>\s*"
        r"<chamber_num>\s*(4|3|2|1)\s*</chamber_num>\s*"
        r"<flow_num>\s*(Two|Single)\s*</flow_num>\s*"
        r"<flow_pattern>\s*(Equal|Unequal)\s*</flow_pattern>\s*"
        r"<answer>\s*("
        r"Normal|Functional Single Ventricle|"
        r"Atrioventricular Septal Defect|Hypoplastic Ventricles"
        r")\s*</answer>\s*$",
        re.DOTALL | re.IGNORECASE,
    )
    return 1.0 if pattern.fullmatch(response) else 0.0


def _extract_tag(response: str, tag: str) -> str:
    m = re.search(
        rf"<{tag}>\s*(.*?)\s*</{tag}>",
        response,
        re.IGNORECASE | re.DOTALL,
    )
    return m.group(1).strip() if m else ""


def extract_fine_label(response: str) -> str:
    value = _extract_tag(response, "answer").strip()
    value_lower = value.lower()
    allowed = {x.lower() for x in FINE_LABELS}
    return value_lower if value_lower in allowed else ""


def extract_chamber_num(response: str) -> str:
    value = _extract_tag(response, "chamber_num").strip()
    return value if value in CHAMBER_LABELS else ""


def extract_flow_num(response: str) -> str:
    value = _extract_tag(response, "flow_num").strip()
    return value if value in FLOW_NUM_LABELS else ""


def extract_flow_pattern(response: str) -> str:
    value = _extract_tag(response, "flow_pattern").strip()
    return value if value in FLOW_PATTERN_LABELS else ""


def fine_accuracy_reward(response: str, ground_truth: str) -> float:
    pred = extract_fine_label(response)
    gt = str(ground_truth).lower().strip()
    return 1.0 if pred and pred == gt else 0.0


def chamber_num_reward_exact(response: str, chamber_num_ground_truth: str) -> float:
    pred = extract_chamber_num(response)
    gt = str(chamber_num_ground_truth).strip()
    return 1.0 if pred and pred == gt else 0.0


def flow_num_reward(response: str, flow_num_ground_truth: str) -> float:
    pred = extract_flow_num(response)
    gt = str(flow_num_ground_truth).strip()
    return 1.0 if pred and pred == gt else 0.0


def flow_pattern_reward(response: str, flow_pattern_truth: str) -> float:
    pred = extract_flow_pattern(response)
    gt = str(flow_pattern_truth).strip()
    return 1.0 if pred and pred == gt else 0.0


def compute_score(
    reward_inputs: List[Dict[str, Any]],
    format_weight: float = 0.10,
    concept_weight: float = 0.10,
    fine_weight: float = 0.80,
) -> List[Dict[str, float]]:
    total = format_weight + concept_weight + fine_weight
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0, got {total}")

    scores: List[Dict[str, float]] = []

    for reward_input in reward_inputs:
        response = reward_input["response"]
        ground_truth = reward_input["ground_truth"]

        chamber_gt = reward_input["chamber_num_ground_truth"]
        flow_num_gt = reward_input["flow_num_ground_truth"]
        flow_pattern_gt = reward_input["flow_pattern_truth"]

        format_score = format_reward(response)
        chamber_score = chamber_num_reward_exact(response, chamber_gt)
        flow_num_score = flow_num_reward(response, flow_num_gt)
        flow_pattern_score = flow_pattern_reward(response, flow_pattern_gt)
        concept_score = (chamber_score + flow_num_score + flow_pattern_score) / 3.0
        accuracy_score = fine_accuracy_reward(response, ground_truth)

        overall = (
            format_weight * format_score
            + concept_weight * concept_score
            + fine_weight * accuracy_score
        )

        scores.append(
            {
                "overall": overall,
                "format": format_score,
                "concept": concept_score,
                "chamber_num": chamber_score,
                "flow_num": flow_num_score,
                "flow_pattern": flow_pattern_score,
                "accuracy": accuracy_score,
            }
        )

    return scores


def compute_score_118(reward_inputs: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    return compute_score(
        reward_inputs,
        format_weight=0.10,
        concept_weight=0.10,
        fine_weight=0.80,
    )


def compute_score_136(reward_inputs: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    return compute_score(
        reward_inputs,
        format_weight=0.10,
        concept_weight=0.30,
        fine_weight=0.60,
    )


def compute_score_10585(reward_inputs: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    return compute_score(
        reward_inputs,
        format_weight=0.10,
        concept_weight=0.05,
        fine_weight=0.85,
    )
