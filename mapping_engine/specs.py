"""Validated data-driven exercise profiles. No code changes for new rule sets."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FEATURES = {"knee_angle", "hip_angle", "elbow_angle", "shoulder_angle", "trunk_lean", "hip_ankle_height", "body_line_angle"}
VALID_WHEN = {"moving", "peak", "complete", "all"}
VALID_OPERATORS = {"min", "max"}


def list_exercises():
    return sorted(p.stem for p in (ROOT / "configs").glob("*.json") if p.stem != "auto_feedback")


def load_spec(exercise):
    """Load a profile by identifier or absolute path; reject invalid/ambiguous configs."""
    candidate = Path(exercise)
    path = candidate if candidate.is_file() else ROOT / "configs" / (str(exercise) + ".json")
    if not path.exists():
        raise FileNotFoundError(f"Unknown exercise profile {exercise!r}. Available: {list_exercises()}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ["id", "title", "phase", "rules", "reference"]:
        if key not in data:
            raise ValueError(f"{path}: missing {key}")
    ph = data["phase"]
    if ph["feature"] not in FEATURES or float(ph["start_value"]) == float(ph["peak_value"]):
        raise ValueError("Invalid phase feature / degenerate phase baseline")
    codes = []
    for rule in data["rules"]:
        for key in ["code", "feature", "operator", "value", "when", "message", "joint"]:
            if key not in rule:
                raise ValueError(f"Rule missing {key}: {rule}")
        if rule["feature"] not in FEATURES or rule["operator"] not in VALID_OPERATORS or rule["when"] not in VALID_WHEN:
            raise ValueError(f"Invalid rule: {rule}")
        if int(rule.get("persistence", 1)) < 1:
            raise ValueError("Rule persistence must be positive")
        codes.append(rule["code"])
    if len(set(codes)) != len(codes):
        raise ValueError("Duplicate rule codes")
    return data
