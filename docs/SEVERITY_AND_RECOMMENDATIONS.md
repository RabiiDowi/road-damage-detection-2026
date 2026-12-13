# Severity estimation and maintenance suggestions

> **Status: prototype, rule-based, not validated against field measurements.**
> These layers turn detector output into something a road-maintenance user can act on. They are
> transparent, configurable heuristics. They are **not** a substitute for a pavement-condition
> survey or a professional engineering inspection.

Code: [`ml/roaddamage/severity.py`](../ml/roaddamage/severity.py),
[`ml/roaddamage/recommendation.py`](../ml/roaddamage/recommendation.py)
Configuration: [`ml/configs/severity.yaml`](../ml/configs/severity.yaml),
[`ml/configs/recommendations.yaml`](../ml/configs/recommendations.yaml)

## 1. Severity (Low / Medium / High)

For every detection we compute **one size metric**, chosen per damage type because different
distress types are measured differently in pavement-condition practice (area for potholes and
alligator cracking, length for linear cracks):

| Class | Metric | Definition |
|---|---|---|
| pothole | `area_ratio` | box area / approximate road area |
| alligator_crack | `area_ratio` | box area / approximate road area |
| longitudinal_crack, transverse_crack | `length_ratio` | max(box width / image width, box height / road height) |

**Approximate road area.** RDD2022 images are forward-facing vehicle-mounted views in which the
road occupies roughly the lower part of the frame. We therefore approximate
`road area = image area × road_region_fraction` (default 0.6) and
`road height = image height × road_region_fraction`. This is a coarse approximation. A road
segmentation model would be the principled replacement (see Future work).

**Thresholds.** The metric is compared with two configurable thresholds `[low_max, medium_max]`:

```
metric <  low_max                -> Low
low_max <= metric < medium_max   -> Medium
metric >= medium_max             -> High
```

**Calibration (data-driven, relative).** Thresholds are not hand-picked magic numbers. They are
calibrated on the ground-truth training boxes by `ml/analyze_box_sizes.py`:

* `low_max` = **median** (p50) of the class's metric,
* `medium_max` = **85th percentile**.

So "High" means *among the largest ~15% of defects of this type in the training data*,
"Medium" the next 35% and "Low" the smaller half. This makes the scale consistent across
classes and reproducible, but it is a **relative** scale for this dataset, not an engineering
standard.

| Class | Metric | Low below (p50) | High from (p85) | Share Low / Med / High (train GT) |
|---|---|---|---|---|
| pothole | area_ratio | 0.013 (1.3% of road area) | 0.063 | 49% / 36% / 15% |
| alligator_crack | area_ratio | 0.14 | 0.32 | 50% / 34% / 16% |
| longitudinal_crack | length_ratio | 0.24 | 0.36 | 51% / 35% / 13% |
| transverse_crack | length_ratio | 0.24 | 0.36 | 50% / 27% / 23% |

Linear cracks share pooled thresholds (longitudinal + transverse). The histogram with the
thresholds is saved as `outputs/evaluation/severity_metric_distribution.png`.

**Cluster escalation.** Several defects close together usually indicate broader pavement
deterioration. If a detection has at least `min_neighbours` (default 2) other detections whose
box centres lie within `radius_ratio × image diagonal` (default 0.25), its level is raised by one
step. The output always states when this happened (`escalated_by_cluster`).

**Why confidence does not change severity.** A less confident detection is not a less severe
defect. Mixing the two would hide uncertainty. Instead, detections with confidence below
`verification_confidence` (0.40) get `needs_verification: true` and the UI shows a
"verify manually" badge.

**Report-level severity** is the worst severity among the image's detections.

Every detection carries a human-readable trace, e.g.

```
area_ratio = 0.083 (share of road area); thresholds Low < 0.01 <= Medium < 0.04 <= High -> High
```

### Known limitations of image-based severity

* **No depth.** Pothole severity in engineering standards depends strongly on *depth*, which a
  single RGB image cannot measure.
* **Perspective.** The same defect looks larger near the camera (bottom of the frame) than far
  away. We do not correct for perspective, because camera height and pitch are unknown.
* **Bounding boxes over-estimate area** for thin or diagonal cracks.
* **Camera/dataset dependence.** Thresholds tuned for dash-cam images will not transfer to drone
  or hand-held photos without recalibration.

## 2. Suggested maintenance actions

A lookup table maps (damage group, severity) to an action and a priority
(`routine` < `planned` < `urgent`). Classes are first mapped to a rule group
(`longitudinal_crack` and `transverse_crack` → `linear_crack`), so new classes can reuse
existing rules.

| Group | Low | Medium | High |
|---|---|---|---|
| pothole | Monitor and schedule minor patching | Localized asphalt patching | Urgent patching + inspection of surrounding pavement/base |
| linear_crack | Crack sealing | Sealing + pavement condition inspection | Consider resurfacing; structural inspection may be required |
| alligator_crack | Seal and monitor | Partial-depth patching + drainage/base inspection | Full-depth repair or resurfacing; structural inspection |

Every recommendation is labelled **"Suggested maintenance action"** and carries this disclaimer:
*"Automated suggestion from an image-based prototype. Not a professional engineering diagnosis;
confirm with an on-site inspection."* If no rule exists for a class, a fallback
("Manual inspection recommended") is returned instead of failing.

## 3. Validation status

| Layer | Validated? | How it could be validated |
|---|---|---|
| Detection | **Yes**: P, R, mAP on a held-out test split | n/a |
| Explanation | Partially: deletion test vs random baseline | User study with road engineers |
| Severity | **No** | Compare with expert severity ratings or depth/area measurements (e.g. PCI survey data) |
| Recommendation | **No** | Review of rules by a pavement engineer; compare with work orders |
