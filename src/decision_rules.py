"""Transparent rule layer: predicted class -> (threat level, driving action, explanation).

This layer is NOT learned. It is a fixed, auditable table so that the only
benchmarked ML component is the classifier. Two safety mechanisms sit on top:

1. Low-confidence fallback: if the top-class probability is below
   `confidence_threshold`, the action is the cautious "SLOW DOWN – uncertain object".
2. High-threat override: if any HIGH-threat class (pedestrian, cyclist, stop,
   red light) has probability >= `high_threat_override`, its action is taken even
   if it is not the top class. This trades false alarms for fewer missed hazards,
   which is the right trade-off when a miss can injure someone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import CFG, CLASSES

LEVELS = ["NONE", "LOW", "MEDIUM", "HIGH"]

RULES: dict[str, tuple[str, str, str]] = {
    "pedestrian":          ("HIGH",   "BRAKE – pedestrian ahead",
                            "Vulnerable road user; may step into the lane without warning."),
    "cyclist":             ("HIGH",   "SLOW DOWN – cyclist, keep 1.5 m lateral distance",
                            "Vulnerable road user; can swerve or fall."),
    "stop":                ("HIGH",   "STOP – full stop at the line",
                            "Legal obligation; failing to stop risks a side collision."),
    "traffic_light_red":   ("HIGH",   "STOP – red light",
                            "Legal obligation; cross traffic has right of way."),
    "children_crossing":   ("MEDIUM", "REDUCE SPEED – children may cross",
                            "Warning sign: school / playground area ahead."),
    "yield":               ("MEDIUM", "YIELD – give way to crossing traffic",
                            "Must let priority traffic pass; stop only if needed."),
    "no_entry":            ("MEDIUM", "DO NOT ENTER – reroute",
                            "Entering would mean driving against traffic."),
    "truck":               ("MEDIUM", "KEEP DISTANCE – large vehicle, avoid blind spot",
                            "Long braking distance and large blind spots."),
    "car":                 ("LOW",    "KEEP DISTANCE – 2-second rule",
                            "Normal traffic; keep a safe following distance."),
    "speed_limit_30":      ("LOW",    "REDUCE SPEED TO 30 km/h",
                            "Speed limit; typical of residential / school zones."),
    "speed_limit_50":      ("LOW",    "LIMIT SPEED TO 50 km/h",
                            "Speed limit; typical urban limit."),
    "traffic_light_green": ("NONE",   "CONTINUE – proceed with caution",
                            "Right of way, but watch for late pedestrians."),
    "background":          ("NONE",   "CONTINUE",
                            "No relevant object in this region."),
}
UNCERTAIN = ("MEDIUM", "SLOW DOWN – uncertain object",
             "Classifier is not confident; the cautious default is to slow down.")
assert set(RULES) == set(CLASSES), "every class needs a rule"


@dataclass
class Decision:
    predicted: str
    confidence: float
    threat: str
    action: str
    explanation: str
    reason: str          # which mechanism produced the action


def decide(proba: np.ndarray, threshold: float | None = None, override: float | None = None) -> Decision:
    threshold = CFG["decision"]["confidence_threshold"] if threshold is None else threshold
    override = CFG["decision"]["high_threat_override"] if override is None else override
    k = int(np.argmax(proba))
    pred, conf = CLASSES[k], float(proba[k])
    # 1. high-threat override (strongest HIGH-threat alternative)
    high = [(proba[i], c) for i, c in enumerate(CLASSES) if RULES[c][0] == "HIGH" and c != pred]
    if RULES[pred][0] != "HIGH" and high:
        p, c = max(high)
        if p >= override:
            t, a, e = RULES[c]
            return Decision(pred, conf, t, a, e, f"safety override: P({c}) = {p:.2f} >= {override}")
    # 2. low-confidence fallback (never downgrades a confident HIGH prediction)
    if conf < threshold and RULES[pred][0] != "HIGH":
        t, a, e = UNCERTAIN
        return Decision(pred, conf, t, a, e, f"low confidence ({conf:.2f} < {threshold})")
    if conf < threshold:   # uncertain but HIGH-threat top class: keep the cautious HIGH action
        t, a, e = RULES[pred]
        return Decision(pred, conf, t, a, e, f"low confidence but HIGH-threat class kept ({conf:.2f})")
    t, a, e = RULES[pred]
    return Decision(pred, conf, t, a, e, "rule table")


# Within one threat level the more restrictive action wins (e.g. "STOP – red light" beats
# "SLOW DOWN – cyclist"); confidence only breaks the remaining ties.
ACTION_RANK = ["BRAKE", "STOP", "SLOW DOWN", "YIELD", "DO NOT ENTER", "REDUCE SPEED", "KEEP DISTANCE",
               "LIMIT SPEED", "CONTINUE"]


def _restrictiveness(action: str) -> int:
    return next((len(ACTION_RANK) - i for i, a in enumerate(ACTION_RANK) if action.startswith(a)), 0)


def scene_action(decisions: list[Decision]) -> Decision:
    """The overall action for a scene: highest threat level, then most restrictive action."""
    return max(decisions, key=lambda d: (LEVELS.index(d.threat), _restrictiveness(d.action), d.confidence))


def rules_markdown() -> str:
    lines = ["| Class | Threat | Action | Why |", "|---|---|---|---|"]
    for c in sorted(CLASSES, key=lambda c: -LEVELS.index(RULES[c][0])):
        t, a, e = RULES[c]
        lines.append(f"| `{c}` | **{t}** | {a} | {e} |")
    t, a, e = UNCERTAIN
    lines.append(f"| *confidence < {CFG['decision']['confidence_threshold']}* | **{t}** | {a} | {e} |")
    lines.append(f"| *any HIGH class with P ≥ {CFG['decision']['high_threat_override']}* | **HIGH** | "
                 "that class's action | Safety override: a missed hazard costs more than a false alarm. |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(rules_markdown())
