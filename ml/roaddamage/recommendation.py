"""Rule-based maintenance suggestions (damage type x severity -> action).

Rules are loaded from ``ml/configs/recommendations.yaml``. The output is always
labelled as a *suggested maintenance action*, never as an engineering diagnosis.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

PRIORITY_ORDER = ["routine", "planned", "urgent"]


@dataclass
class Recommendation:
    label: str
    action: str
    priority: str
    rule_group: str
    disclaimer: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RecommendationEngine:
    def __init__(self, config: dict[str, Any]):
        self.label = config.get("label", "Suggested maintenance action")
        self.disclaimer = " ".join(str(config.get("disclaimer", "")).split())
        self.class_groups: dict[str, str] = config.get("class_groups", {})
        self.rules: dict[str, dict] = config.get("rules", {})
        self.fallback = config.get("fallback", {"action": "Manual inspection recommended.", "priority": "planned"})
        for group, by_sev in self.rules.items():
            for sev, rule in by_sev.items():
                if sev not in ("Low", "Medium", "High"):
                    raise ValueError(f"unknown severity '{sev}' in rule group '{group}'")
                if rule.get("priority") not in PRIORITY_ORDER:
                    raise ValueError(f"invalid priority in {group}/{sev}")

    @classmethod
    def from_config(cls) -> "RecommendationEngine":
        from .config import load_config

        return cls(load_config("recommendations.yaml"))

    def recommend(self, class_name: str, severity: str) -> Recommendation:
        group = self.class_groups.get(class_name, class_name)
        rule = self.rules.get(group, {}).get(severity)
        if rule is None:
            return Recommendation(self.label, self.fallback["action"], self.fallback["priority"], "fallback",
                                  self.disclaimer)
        return Recommendation(self.label, rule["action"], rule["priority"], group, self.disclaimer)

    @staticmethod
    def overall_priority(priorities: list[str]) -> str | None:
        if not priorities:
            return None
        return max(priorities, key=PRIORITY_ORDER.index)
