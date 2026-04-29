import re
from typing import Any

from mathruler.grader import extract_boxed_content, grade_answer


REWARD_NAME = "chd_v1"
REWARD_TYPE = "batch"

FSV_LABEL = "functional single ventricle"
HV_LABEL = "hypoplastic ventricles"
AVSD_LABEL = "atrioventricular septal defect"

LABEL_ALIASES = {
    "normal": "normal",
    "fsv": FSV_LABEL,
    "functional single ventricle": FSV_LABEL,
    "hv": HV_LABEL,
    "hypoplastic ventricles": HV_LABEL,
    "avsd": AVSD_LABEL,
    "atrioventricular septal defect": AVSD_LABEL,
}


def format_reward(response: str) -> float:
    pattern = re.compile(r"<thinking>.*</thinking>.*\\boxed\{.*\}.*", re.DOTALL)
    format_match = re.fullmatch(pattern, response)
    return 1.0 if format_match else 0.0


def normalize_label(label: str) -> str:
    normalized = re.sub(r"\s+", " ", str(label).strip()).lower()
    return LABEL_ALIASES.get(normalized, normalized)


def extract_label(response: str) -> str:
    return normalize_label(extract_boxed_content(response))


def accuracy_reward(response: str, ground_truth: str) -> float:
    pred = extract_label(response)
    gt = normalize_label(ground_truth)

    # Strongly penalize the collapse of HV/AVSD into FSV.
    if gt in {HV_LABEL, AVSD_LABEL} and pred == FSV_LABEL:
        return -1.0

    answer = extract_boxed_content(response)
    return 1.0 if grade_answer(answer, ground_truth) else 0.0


def compute_score(reward_inputs: list[dict[str, Any]], format_weight: float = 0.1) -> list[dict[str, float]]:
    scores = []
    for reward_input in reward_inputs:
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", reward_input["response"])
        format_score = format_reward(response)
        accuracy_score = accuracy_reward(response, reward_input["ground_truth"])
        overall = (1 - format_weight) * accuracy_score + format_weight * format_score
        scores.append(
            {
                "overall": overall,
                "format": format_score,
                "accuracy": accuracy_score,
            }
        )

    return scores
