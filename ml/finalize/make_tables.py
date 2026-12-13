"""Presentation-ready tables from outputs/evaluation/final_model/final_evaluation.json."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
D = json.loads((REPO / "outputs/evaluation/final_model/final_evaluation.json").read_text())
ROWS = [("longitudinal_crack", "Longitudinal crack"), ("transverse_crack", "Transverse crack"),
        ("alligator_crack", "Alligator crack"), ("pothole", "Pothole"), ("overall", "**Overall**")]
f3 = lambda x: "–" if x is None else f"{x:.3f}"  # noqa: E731
pct = lambda x: "–" if x is None else f"{100 * x:.1f}%"  # noqa: E731


def perf(ds, op, ci):
    t = D[ds][op]; c = D[ds].get(ci, {})
    out = ["| Damage type | GT instances | TP | FP | FN | Precision | Recall | F1 (95% CI) | AP50 | AP50:95 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for k, lab in ROWS:
        v = t[k]; ci_f1 = c.get(k, {}).get("F1")
        f1 = f"{v['F1']:.3f}" + (f" [{ci_f1[0]:.3f}, {ci_f1[1]:.3f}]" if ci_f1 else "")
        ap_lab = " (mAP)" if k == "overall" else ""
        out.append(f"| {lab} | {v['n_gt']:,} | {v['tp']:,} | {v['fp']:,} | {v['fn']:,} | {v['P']:.3f} | {v['R']:.3f} | {f1} | "
                   f"{v['AP50']:.3f}{ap_lab} | {v['AP50_95']:.3f} |")
    return "\n".join(out)


def conf(ds, op):
    t = D[ds][op]
    out = ["| Damage type | Detections | Raw conf. mean / median | Calibrated conf. mean / median | "
           "Calibrated conf. of correct detections (mean) | Observed precision | ECE raw → calibrated |",
           "|---|---|---|---|---|---|---|"]
    for k, lab in ROWS:
        v = t[k]
        out.append(f"| {lab} | {v['tp'] + v['fp']:,} | {f3(v['raw_mean'])} / {f3(v['raw_median'])} | "
                   f"{f3(v['cal_mean'])} / {f3(v['cal_median'])} | {f3(v['cal_mean_tp'])} | {v['P']:.3f} | "
                   f"{f3(v['ECE_raw'])} → {f3(v['ECE_cal'])} |")
    return "\n".join(out)


def thresholds(ds):
    ops = [("before_default_0.25", "Default 0.25 (before)", "ci_before"),
           ("after_optimised_candidate", "Val-optimised per-class F1 (after)", "ci_after_candidate"),
           ("supplementary_precision70", "Supplementary: precision ≥ 0.70 on val", "ci_precision70")]
    out = ["| Operating point | Thresholds (long / trans / allig / pothole) | TP | FP | FN | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) |",
           "|---|---|---|---|---|---|---|---|"]
    for op, lab, ci in ops:
        t = D[ds][op]; c = D[ds][ci]["overall"]; o = t["overall"]
        th = " / ".join(f"{t[k]['threshold']:.2f}" for k, _ in ROWS[:4])
        out.append(f"| {lab} | {th} | {o['tp']:,} | {o['fp']:,} | {o['fn']:,} | {o['P']:.3f} [{c['P'][0]:.3f}, {c['P'][1]:.3f}] | "
                   f"{o['R']:.3f} [{c['R'][0]:.3f}, {c['R'][1]:.3f}] | {o['F1']:.3f} [{c['F1'][0]:.3f}, {c['F1'][1]:.3f}] |")
    out += ["", "Per class (P / R / F1):", "",
            "| Damage type | Default 0.25 | Val-optimised (after) | Precision ≥ 0.70 target |", "|---|---|---|---|"]
    for k, lab in ROWS:
        cells = []
        for op, _, _ in ops:
            v = D[ds][op][k]; th = "" if k == "overall" else f" @ {v['threshold']:.2f}"
            cells.append(f"{v['P']:.3f} / {v['R']:.3f} / {v['F1']:.3f}{th}")
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(out)


N = {"Czech+India": 452, "Japan": 1271, "US": 725, "China MotorBike (unseen)": 1977}
sel = D["selection"]; cv = sel["threshold_cv"]; cc = sel["calibration_cv"]
P, U = "pooled_CI_Japan_US", "unseen_China_MotorBike"
md = f"""# Final model: consolidated results

**Model:** YOLO11s at 640 px (`models/yolo11s_rdd_expanded640.pt`, run `{D['model']}`).
- Trained on Czech+India+Japan+US with repeat-factor sampling.
- Selected on validation only.

**Held-out test set:** pooled Czech+India+Japan+US test sets ({D[P]['n_images']:,} images).
- Precision, recall, F1 and TP/FP/FN are counted directly over all pooled detections and ground truths.
- AP is computed from the pooled predictions (Ultralytics convention: conf 0.001, NMS 0.6).
- No country-level averaging is used anywhere.

**Unseen-domain evaluation:** China MotorBike ({D[U]['n_images']:,} images) is reported separately. It was never used for training, validation, calibration, threshold choice or final model selection.

**Test-set use (disclosure):** the earlier Session 1–2 recipe decisions (keep RFS, add Japan and US data) were informed by test-set results, with China MotorBike scores visible at the time. All final choices (model, seed, calibration, thresholds) used `val_b2` only. The in-domain test numbers should therefore be read as slightly optimistic.

**Matching:**
- A detection is correct (TP) if it matches an unmatched ground-truth box of the same class with IoU ≥ 0.5 (greedy, highest confidence first).
- The app's post-processing is used: 640 px, NMS IoU 0.5.

**Confidence intervals:** 95% CIs come from a bootstrap over 25-frame image groups (B = 1,000).

## 1. Detection performance at the final operating point (conf 0.25, all classes)

This table shows how well the model finds each damage type. Calibration does **not** change any number in it.

{perf(P, 'final_operating_point', 'ci_before')}

## 2. Confidence: raw vs calibrated (same detections as Table 1)

**Raw confidence** is the YOLO score.

**Calibrated confidence** is the estimated probability that a detection is correct.
- It comes from a per-class Platt map fitted on validation only.
- Calibration is monotone within each class, so it changes what the app *displays*, not which defects are detected or missed.
- ECE is the expected calibration error over 10 equal-width bins; lower is better.

{conf(P, 'final_operating_point')}

**Reading:**
- Raw scores **under-state** reliability. For example, transverse-crack detections score 0.44 on average, but 60% of them are correct.
- After calibration the displayed confidence matches the observed precision for every class (ECE ≤ 0.06).

## 3. Threshold optimisation: before vs after (detection performance)

**How the thresholds were chosen:**
- All thresholds were fitted on validation (val_b2) only.
- Variants were compared by 5-fold grouped cross-validation inside validation (out-of-fold F1):
  - default 0.25: {cv['default_0.25']['F1_overall']:.4f};
  - global optimum: {cv['global']['F1_overall']:.4f};
  - per-class optimum: {cv['per_class']['F1_overall']:.4f}.
- Tuning did **not** improve on the default out-of-fold, so **0.25 is kept for all classes**. In other words, 0.25 is already F1-optimal for this model.
- Disclosure: the default was added as an explicit candidate after the validation CV results were seen. The test results played no part in that decision.
- The tuned candidate and a precision-targeted point are shown for transparency.
- Thresholds were not raised to hide weak predictions. The precision ≥ 0.70 point is **not deployed**; it shows what higher precision would cost in recall.

{thresholds(P)}

## 4. Unseen-domain generalisation: China MotorBike (never used for fitting or final selection)

{perf(U, 'final_operating_point', 'ci_before')}

{conf(U, 'final_operating_point')}

{thresholds(U)}

**Reading:**
- Out of domain, recall drops sharply (0.23 vs 0.58), mainly because cracks are missed. Precision falls less (0.53 vs 0.63).
- Pothole precision collapses (0.14): most pothole detections on China MotorBike are false positives.
- Calibration still roughly halves the overall ECE out of domain, but **not for potholes**, where the calibrated scores remain over-confident. The calibration was fitted in-domain and does not transfer for that class.

## 5. Calibration method selection (validation, 5-fold grouped CV, detections with score ≥ 0.05)

| Method | Brier score (lower is better) | ECE |
|---|---|---|
| Raw scores | {cc['raw']['brier']:.4f} | {cc['raw']['ece']:.4f} |
| Global Platt | {cc['global_platt']['brier']:.4f} | {cc['global_platt']['ece']:.4f} |
| **Per-class Platt (chosen: lowest cross-validated Brier score, criterion fixed before fitting)** | {cc['per_class_platt']['brier']:.4f} | {cc['per_class_platt']['ece']:.4f} |
| Per-class isotonic | {cc['per_class_isotonic']['brier']:.4f} | {cc['per_class_isotonic']['ece']:.4f} |

## 6. Reference only: per-country results at the final operating point (not used for any decision)

| Test set | Images | GT | P | R | F1 | mAP50 | mAP50:95 | ECE raw → cal |
|---|---|---|---|---|---|---|---|---|
""" + "\n".join(
    f"| {lab} | {N[lab]:,} | {v['n_gt']:,} | {v['P']:.3f} | {v['R']:.3f} | {v['F1']:.3f} | {v['AP50']:.3f} | {v['AP50_95']:.3f} | {v['ECE_raw']:.3f} → {v['ECE_cal']:.3f} |"
    for lab, v in [(n, D['per_country_after'][k]) for k, n in
                   [("test_ci", "Czech+India"), ("test_japan", "Japan"), ("test_us", "US"), ("test_unseen_cm", "China MotorBike (unseen)")]]) + "\n"
(REPO / "outputs/evaluation/final_model/FINAL_RESULTS_TABLES.md").write_text(md)
print(md)

# ---- latency, size and severity checks (appended sections) ----
LT = REPO / "outputs/evaluation/final_model/latency.json"; SV = REPO / "outputs/evaluation/final_model/severity_check.json"
extra = ""
if LT.exists():
    lt = json.loads(LT.read_text())["models"]
    rows = [("File size (MB)", "file_mb", None), ("Parameters (M)", "parameters_M", None), ("GFLOPs at 640 px", "GFLOPs_640", None),
            ("Model inference, Apple M1 GPU (MPS)", "inference_mps", "x"), ("Model inference, CPU only", "inference_cpu", "x"),
            ("Full analysis, no XAI (detection + severity + recommendation)", "pipeline_without_xai_mps", "x"),
            ("Full analysis with per-detection HiResCAM", "pipeline_with_xai_mps", "x"),
            ("Full application request (upload → stored report, POST /api/detect)", "api_request_end_to_end", "x")]
    ks = list(lt)
    extra += "\n## 7. Model size, inference latency and application processing time\n\n"
    extra += "Measured on an Apple M1 laptop (8 GB). 60 held-out test images (20 per country), 5 warm-up runs. Times are mean / median / 90th percentile in ms.\n\n"
    extra += f"| Measure | {ks[0]} | {ks[1]} |\n|---|---|---|\n"
    for lab, k, t in rows:
        cell = lambda v: f"{v[k]}" if t is None else f"{v[k]['mean_ms']:.0f} / {v[k]['median_ms']:.0f} / {v[k]['p90_ms']:.0f}"  # noqa: E731
        extra += f"| {lab} | {cell(lt[ks[0]])} | {cell(lt[ks[1]])} |\n"
    extra += f"| Mean detections per image | {lt[ks[0]]['mean_detections_per_image']} | {lt[ks[1]]['mean_detections_per_image']} |\n"
    extra += "\nAbout 90% of the application time is the HiResCAM step, which needs one backward pass per detection.\n"
if SV.exists():
    sv = json.loads(SV.read_text()); ag = sv["severity_agreement_pred_vs_gt_box"]
    extra += "\n## 8. Severity and recommendation checks (pooled CI+Japan+US test, final model)\n\n"
    extra += (f"**Coverage:** {sv['detections']:,} detections on {sv['images']:,} images. Every detection received a severity level and a class-specific maintenance rule; "
              f"there were {sv['fallback_recommendations']} fallback recommendations.\n\n"
              "**Box-size sensitivity of severity:** for each correct detection, the severity computed from the predicted box is compared with the severity from its matched ground-truth box (same rules).\n\n"
              "| Damage type | Correct detections | Same severity | Within one level | Predicted higher | Predicted lower |\n|---|---|---|---|---|---|\n")
    for k, lab in ROWS[:4]:
        v = ag[k]; extra += f"| {lab} | {v['n_tp']:,} | {pct(v['exact'])} | {pct(v['within_one_level'])} | {pct(v['pred_higher'])} | {pct(v['pred_lower'])} |\n"
    extra += f"| **Overall** | {ag['overall']['n_tp']:,} | {pct(ag['overall']['exact'])} | {pct(ag['overall']['within_one_level'])} | | |\n"
    fl = sv["flag"]
    extra += (f"\n**Manual-verification flag** (calibrated confidence < {sv['verification_threshold_calibrated']:.2f}):\n"
              f"- Flagged: {fl['flagged']['n']:,} detections ({pct(fl['flagged']['share'])}), observed precision {fl['flagged']['observed_precision']:.3f}.\n"
              f"- Not flagged: {fl['unflagged']['n']:,} detections, observed precision {fl['unflagged']['observed_precision']:.3f}.\n"
              "- So the flag picks out the detections that are actually less reliable.\n")
(REPO / "outputs/evaluation/final_model/FINAL_RESULTS_TABLES.md").write_text(md + extra)

# ---- explanation faithfulness (appended) ----
XS = REPO / "outputs/evaluation/yolo11s_rdd_expanded640/xai_v2/summary.json"
if XS.exists():
    x = json.loads(XS.read_text())
    t = (f"\n## 9. Explanation faithfulness (HiResCAM deletion test, final model)\n\n"
         f"**Setup:** {x['images']} Czech+India test images with {x['detections']} detections. Each row greys out the share of image pixels "
         "that the heatmap ranks highest, then re-runs the model.\n\n"
         "The values are the mean relative drop of the detection's score.\n\n"
         "| Pixels removed | HiResCAM | Random (matched in-box share) | EigenCAM | Random (global) | HiResCAM − matched [95% CI], Wilcoxon p |\n|---|---|---|---|---|---|\n")
    for f in x["fractions"]:
        m = lambda k: x["means"][f"{k}@{f}"]["region_score_rel_drop"]["mean"]  # noqa: E731
        pr = x["paired_gradcam_minus_control"][f"vs_random_matched@{f}"]["region_score_rel_drop"]
        t += (f"| {f * 100:.0f}% | {pct(m('gradcam'))} | {pct(m('random_matched'))} | {pct(m('eigencam'))} | {pct(m('random_global'))} | "
              f"+{pr['mean_diff'] * 100:.1f} pp [{pr['ci95'][0] * 100:.1f}, {pr['ci95'][1] * 100:.1f}], p = {pr['wilcoxon_p']:.1e} |\n")
    t += (f"\n- Heatmap mass inside the detection's own box: {pct(x['heatmap_mass_in_box_mean'])}.\n"
          "- Caveats: greying pixels is itself an out-of-distribution perturbation, and the test measures faithfulness to the model, not whether the model is right.\n")
    (REPO / "outputs/evaluation/final_model/FINAL_RESULTS_TABLES.md").write_text(md + extra + t)
