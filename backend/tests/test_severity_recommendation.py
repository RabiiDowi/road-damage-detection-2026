"""Unit tests for the rule-based severity and recommendation layers (no model needed)."""
import pytest

from roaddamage.recommendation import RecommendationEngine
from roaddamage.severity import SeverityEstimator

CFG = {
    "road_region_fraction": 0.5,
    "classes": {
        "pothole": {"metric": "area_ratio", "thresholds": [0.01, 0.05]},
        "longitudinal_crack": {"metric": "length_ratio", "thresholds": [0.2, 0.5]},
    },
    "default": {"metric": "area_ratio", "thresholds": [0.02, 0.08]},
    "clustering": {"enabled": True, "min_neighbours": 2, "radius_ratio": 0.2},
    "verification_confidence": 0.4,
}
W = H = 1000  # road area = 500,000 px^2, road height = 500 px


def det(cls, bbox, conf=0.9):
    return {"class_name": cls, "bbox": bbox, "confidence": conf}


@pytest.fixture
def sev():
    return SeverityEstimator({**CFG, "clustering": {"enabled": False}})


@pytest.mark.parametrize("side,expected", [(50, "Low"), (100, "Medium"), (200, "High")])
def test_pothole_area_thresholds(sev, side, expected):
    # area ratios: 2500/5e5=0.005 (Low), 1e4/5e5=0.02 (Medium), 4e4/5e5=0.08 (High)
    (r,) = sev.assess([det("pothole", [0, 0, side, side])], W, H)
    assert r.level == expected
    assert r.metric == "area_ratio"


def test_threshold_boundaries_are_inclusive_upwards(sev):
    assert sev.level_from(0.01, [0.01, 0.05]) == "Medium"
    assert sev.level_from(0.05, [0.01, 0.05]) == "High"
    assert sev.level_from(0.0099, [0.01, 0.05]) == "Low"


def test_length_ratio_uses_road_height_for_vertical_cracks(sev):
    # 300 px tall crack / (1000 * 0.5) road height = 0.6 -> High
    (r,) = sev.assess([det("longitudinal_crack", [400, 500, 420, 800])], W, H)
    assert r.metric == "length_ratio"
    assert r.metric_value == pytest.approx(0.6)
    assert r.level == "High"


def test_unknown_class_uses_default_rule(sev):
    (r,) = sev.assess([det("rutting", [0, 0, 10, 10])], W, H)
    assert r.thresholds == [0.02, 0.08]


def test_cluster_escalation():
    est = SeverityEstimator(CFG)
    dets = [det("pothole", [100, 100, 130, 130]), det("pothole", [150, 100, 180, 130]),
            det("pothole", [200, 100, 230, 130])]
    res = est.assess(dets, W, H)
    assert all(r.base_level == "Low" for r in res)
    assert all(r.level == "Medium" and r.escalated_by_cluster for r in res)


def test_isolated_detections_not_escalated():
    est = SeverityEstimator(CFG)
    dets = [det("pothole", [0, 0, 30, 30]), det("pothole", [900, 900, 930, 930])]
    assert [r.level for r in est.assess(dets, W, H)] == ["Low", "Low"]


def test_confidence_flags_but_does_not_change_severity(sev):
    hi, lo = sev.assess([det("pothole", [0, 0, 200, 200], 0.9), det("pothole", [0, 0, 200, 200], 0.3)], W, H)
    assert hi.level == lo.level == "High"
    assert not hi.needs_verification and lo.needs_verification


def test_overall_is_worst_level():
    assert SeverityEstimator.overall(["Low", "High", "Medium"]) == "High"
    assert SeverityEstimator.overall([]) is None


@pytest.mark.parametrize("bad", [[0.5, 0.1], [0.1]])
def test_invalid_thresholds_rejected(bad):
    with pytest.raises(ValueError):
        SeverityEstimator({**CFG, "classes": {"pothole": {"metric": "area_ratio", "thresholds": bad}}})


def test_shipped_config_is_valid():
    est = SeverityEstimator.from_config()
    assert {"pothole", "alligator_crack", "longitudinal_crack", "transverse_crack"} <= set(est.class_rules)


# ---------------------------------------------------------------- recommendations
@pytest.fixture
def rec():
    return RecommendationEngine.from_config()


@pytest.mark.parametrize("cls", ["pothole", "longitudinal_crack", "transverse_crack", "alligator_crack"])
@pytest.mark.parametrize("level", ["Low", "Medium", "High"])
def test_every_class_and_level_has_a_rule(rec, cls, level):
    r = rec.recommend(cls, level)
    assert r.rule_group != "fallback"
    assert r.action
    assert r.label == "Suggested maintenance action"
    assert "not a professional engineering diagnosis" in r.disclaimer.lower()


def test_pothole_high_is_urgent(rec):
    r = rec.recommend("pothole", "High")
    assert r.priority == "urgent"
    assert "urgent" in r.action.lower()


def test_crack_low_is_sealing(rec):
    assert "seal" in rec.recommend("transverse_crack", "Low").action.lower()


def test_unknown_class_falls_back(rec):
    r = rec.recommend("rutting", "High")
    assert r.rule_group == "fallback"
    assert "inspection" in r.action.lower()


def test_overall_priority(rec):
    assert rec.overall_priority(["routine", "urgent", "planned"]) == "urgent"
    assert rec.overall_priority([]) is None
