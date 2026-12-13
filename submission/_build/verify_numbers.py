"""Check every number used in the slides, script and Q&A against the evaluation files.
Run with the project venv:  .venv/bin/python submission/_build/verify_numbers.py
Each claim = (text as written, value as written, value recomputed from a file, tolerance = half a unit of the last digit)."""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
B = Path(__file__).parent
J = lambda p: json.loads((REPO / p).read_text())  # noqa: E731
EV = J("outputs/evaluation/final_model/final_evaluation.json")
P, U = EV["pooled_CI_Japan_US"], EV["unseen_China_MotorBike"]
PO, UO = P["final_operating_point"], U["final_operating_point"]
SEL, LAT, SEV = EV["selection"], J("outputs/evaluation/final_model/latency.json")["models"], J("outputs/evaluation/final_model/severity_check.json")
XAI = J("outputs/evaluation/yolo11s_rdd_expanded640/xai_v2/summary.json")
REL = J("outputs/evaluation/final_model/reliability.json")
S4 = J("outputs/evaluation/kaggle_session4/session_analysis.json")
S1U = J("outputs/evaluation/unseen_s1/session_analysis.json")
V4 = J("outputs/evaluation/kaggle_session4_val/session_analysis.json")["local"]
CAL = J("models/yolo11s_rdd_expanded640.calibration.json")
fin, old = LAT["final (YOLO11s expanded640)"], LAT["deployed (YOLO11n full640)"]
ss = S4["seed_stats"]
loc = S4["local"]
mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
b1 = lambda t: mean([loc[f"B1_japan640_rfs_s{i}"][t]["mAP50"] for i in range(3)])  # noqa: E731

C = [  # (label, written, true)
 ("pooled images", 2448, P["n_images"]), ("pooled GT boxes", 4848, PO["overall"]["n_gt"]),
 ("CM images", 1977, U["n_images"]), ("CM boxes", 4650, UO["overall"]["n_gt"]),
 ("mAP50", 0.605, PO["overall"]["AP50"]), ("mAP50:95", 0.299, PO["overall"]["AP50_95"]),
 ("P", 0.631, PO["overall"]["P"]), ("R", 0.584, PO["overall"]["R"]), ("F1", 0.607, PO["overall"]["F1"]),
 ("F1 CI lo", 0.588, P["ci_before"]["overall"]["F1"][0]), ("F1 CI hi", 0.623, P["ci_before"]["overall"]["F1"][1]),
 ("pothole R", 0.46, PO["pothole"]["R"]), ("pothole AP50", 0.495, PO["pothole"]["AP50"]), ("pothole GT", 646, PO["pothole"]["n_gt"]),
 ("CM P", 0.529, UO["overall"]["P"]), ("CM R", 0.233, UO["overall"]["R"]), ("CM R (2dp)", 0.23, UO["overall"]["R"]), ("CM mAP50", 0.265, UO["overall"]["AP50"]),
 ("CM F1", 0.323, UO["overall"]["F1"]), ("CM pothole P", 0.141, UO["pothole"]["P"]),
 ("ECE raw", 0.137, PO["overall"]["ECE_raw"]), ("ECE cal", 0.013, PO["overall"]["ECE_cal"]),
 ("CM ECE raw", 0.106, UO["overall"]["ECE_raw"]), ("CM ECE cal", 0.052, UO["overall"]["ECE_cal"]),
 ("CM pothole ECE raw", 0.289, UO["pothole"]["ECE_raw"]), ("CM pothole ECE cal", 0.394, UO["pothole"]["ECE_cal"]),
 ("raw bin ~0.55 mean conf", 0.55, REL["pooled_CI_Japan_US"]["raw"][3]["mean_conf"]), ("raw bin ~0.55 precision 70%", 0.70, REL["pooled_CI_Japan_US"]["raw"][3]["precision"]),
 ("CV Brier per-class Platt", 0.15148, SEL["calibration_cv"]["per_class_platt"]["brier"]), ("CV Brier global Platt", 0.15151, SEL["calibration_cv"]["global_platt"]["brier"]),
 ("CV Brier isotonic", 0.15200, SEL["calibration_cv"]["per_class_isotonic"]["brier"]), ("CV ECE per-class", 0.020, SEL["calibration_cv"]["per_class_platt"]["ece"]),
 ("CV ECE global", 0.022, SEL["calibration_cv"]["global_platt"]["ece"]), ("CV ECE isotonic", 0.009, SEL["calibration_cv"]["per_class_isotonic"]["ece"]),
 ("OOF F1 default", 0.6088, SEL["threshold_cv"]["default_0.25"]["F1_overall"]), ("OOF F1 per class", 0.6080, SEL["threshold_cv"]["per_class"]["F1_overall"]),
 ("p70 P", 0.697, P["supplementary_precision70"]["overall"]["P"]), ("p70 R", 0.505, P["supplementary_precision70"]["overall"]["R"]),
 ("flag precision", 0.41, SEV["flag"]["flagged"]["observed_precision"]), ("unflagged precision", 0.72, SEV["flag"]["unflagged"]["observed_precision"]),
 ("severity exact", 0.880, SEV["severity_agreement_pred_vs_gt_box"]["overall"]["exact"]), ("test detections", 4489, SEV["detections"]),
 ("XAI HiResCAM 1%", 0.962, XAI["means"]["gradcam@0.01"]["region_score_rel_drop"]["mean"]), ("XAI matched 1%", 0.800, XAI["means"]["random_matched@0.01"]["region_score_rel_drop"]["mean"]),
 ("XAI diff", 0.163, XAI["paired_gradcam_minus_control"]["vs_random_matched@0.01"]["region_score_rel_drop"]["mean_diff"]),
 ("XAI CI lo", 0.108, XAI["paired_gradcam_minus_control"]["vs_random_matched@0.01"]["region_score_rel_drop"]["ci95"][0]),
 ("XAI CI hi", 0.220, XAI["paired_gradcam_minus_control"]["vs_random_matched@0.01"]["region_score_rel_drop"]["ci95"][1]),
 ("XAI p 1.4e-11", 1.4e-11, XAI["paired_gradcam_minus_control"]["vs_random_matched@0.01"]["region_score_rel_drop"]["wilcoxon_p"]),
 ("XAI gone", 0.985, XAI["means"]["gradcam@0.01"]["gone_deployed"]["mean"]), ("XAI in box", 0.87, XAI["heatmap_mass_in_box_mean"]),
 ("XAI detections", 65, XAI["detections"]), ("XAI images", 40, XAI["images"]),
 ("latency request", 324, fin["api_request_end_to_end"]["mean_ms"]), ("inference MPS", 34.6, fin["inference_mps"]["mean_ms"]),
 ("inference MPS old", 16.5, old["inference_mps"]["mean_ms"]), ("CPU", 107, fin["inference_cpu"]["mean_ms"]),
 ("params s", 9.43, fin["parameters_M"]), ("params n", 2.61, old["parameters_M"]), ("GFLOPs", 21.7, fin["GFLOPs_640"]), ("size", 19.2, fin["file_mb"]),
 ("params ratio ~3.6", 3.6, fin["parameters_M"] / old["parameters_M"]),
 # development chart (each test set is the same images at every stage)
 ("A0 CI", 0.364, ss["A0_baseline512"]["test_ci"]["mAP50"]["mean"]), ("A0 Japan", 0.135, ss["A0_baseline512"]["test_japan"]["mAP50"]["mean"]),
 ("A0 US", 0.191, S1U["local"]["A0_baseline512_s0"]["test_us"]["mAP50"]), ("A0 CM", 0.022, S1U["local"]["A0_baseline512_s0"]["test_unseen_cm"]["mAP50"]),
 ("A4 CI", 0.424, ss["A4_full640_rfs"]["test_ci"]["mAP50"]["mean"]), ("A4 Japan", 0.110, ss["A4_full640_rfs"]["test_japan"]["mAP50"]["mean"]),
 ("A4 US", 0.167, S1U["local"]["A4_full640_rfs_s0"]["test_us"]["mAP50"]), ("A4 CM", 0.038, S1U["local"]["A4_full640_rfs_s0"]["test_unseen_cm"]["mAP50"]),
 ("B1 CI (3-seed mean)", 0.470, b1("test_ci")), ("B1 Japan", 0.542, b1("test_japan")), ("B1 US", 0.447, b1("test_us")), ("B1 CM", 0.215, b1("test_unseen_cm")),
 ("B2 CI", 0.491, ss["B2_us640_rfs"]["test_ci"]["mAP50"]["mean"]), ("B2 Japan", 0.549, ss["B2_us640_rfs"]["test_japan"]["mAP50"]["mean"]),
 ("B2 US", 0.596, ss["B2_us640_rfs"]["test_us"]["mAP50"]["mean"]), ("B2 CM", 0.251, ss["B2_us640_rfs"]["test_unseen_cm"]["mAP50"]["mean"]),
 ("C1 CI", 0.495, ss["C1_us640_11s_rfs"]["test_ci"]["mAP50"]["mean"]), ("C1 Japan", 0.568, ss["C1_us640_11s_rfs"]["test_japan"]["mAP50"]["mean"]),
 ("C1 US", 0.633, ss["C1_us640_11s_rfs"]["test_us"]["mAP50"]["mean"]), ("C1 CM", 0.277, ss["C1_us640_11s_rfs"]["test_unseen_cm"]["mAP50"]["mean"]),
 ("C1 CM SD", 0.019, ss["C1_us640_11s_rfs"]["test_unseen_cm"]["mAP50"]["sd"]),
 # validation selection chart
 ("val B1 s0", 0.544, V4["B1_japan640_rfs_s0"]["val_b2"]["mAP50"]), ("val B1 s1", 0.539, V4["B1_japan640_rfs_s1"]["val_b2"]["mAP50"]),
 ("val B1 s2", 0.539, V4["B1_japan640_rfs_s2"]["val_b2"]["mAP50"]), ("val B2 s0", 0.593, V4["B2_us640_rfs_s0"]["val_b2"]["mAP50"]),
 ("val B2 s1", 0.592, V4["B2_us640_rfs_s1"]["val_b2"]["mAP50"]), ("val C1 s0", 0.606, V4["C1_us640_11s_rfs_s0"]["val_b2"]["mAP50"]),
 ("val C1 s1", 0.613, V4["C1_us640_11s_rfs_s1"]["val_b2"]["mAP50"]),
 ("val B3 (0.604 written; MPS re-eval 0.6035, CUDA 0.604)", 0.604, V4["B3_us768_rfs_s0"]["val_b2"]["mAP50"], 0.001),
 ("calibration SHA", 1, int(CAL["weights_sha256"].startswith("6aac96cb"))),
]
bad = 0
for row in C:
    label, w, t = row[:3]
    tol = row[3] if len(row) > 3 else (0.5 * 10 ** -len(str(w).split(".")[1]) + 1e-9 if isinstance(w, float) and "e" not in str(w) else (abs(w) * 0.05 if isinstance(w, float) else 0.5))
    ok = abs(w - t) <= tol
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'}  {label:55s} written {w!s:10s} file {t:.6g}")

# The development-chart and validation-chart values written in build_deck.js must be the ones checked above
deck = (B / "build_deck.js").read_text()
for arr in ["[0.364, 0.424, 0.470, 0.491, 0.495]", "[0.135, 0.110, 0.542, 0.549, 0.568]", "[0.191, 0.167, 0.447, 0.596, 0.633]",
            "[0.022, 0.038, 0.215, 0.251, 0.277]", "[0.544, 0.539, 0.539, 0.593, 0.592, 0.604, 0, 0]", "[0, 0, 0, 0, 0, 0, 0.606, 0.613]"]:
    ok = arr in deck
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'}  deck chart array {arr}")
# The bootstrap differences quoted (from the session reports / report) must appear verbatim in the report
rep = (REPO / "docs/FINAL_REPORT_DRAFT.md").read_text()
for q in ["+0.069 [+0.041, +0.096]", "+0.150 [+0.100, +0.191]", "+0.014 [+0.003, +0.024]", "+0.009 [−0.001, +0.020]", "+0.034 [+0.007, +0.057]",
          "0.16 → 0.32", "−0.026", "0.6088", "0.6080", "88.0%", "96.2%", "80.0%", "+16.3 pp [+10.8, +22.0]", "98.5%", "0.137 to 0.013"]:
    ok = q in rep
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'}  in report: {q}")
# The final academic report (submission/_build/report/FINAL_REPORT.md) must quote the same verified values
rep2 = (B / "report/FINAL_REPORT.md").read_text()
for q in ["+0.069 [+0.041, +0.096]", "+0.150 [+0.100, +0.191]", "+0.014 [+0.003, +0.024]", "+0.009 [−0.001, +0.020]", "+0.034 [+0.007, +0.057]",
          "+16.3 pp [+10.8, +22.0]", "0.607 [0.588, 0.623]", "0.630 [0.603, 0.653]", "0.564 [0.529, 0.595]", "0.659 [0.634, 0.686]", "0.513 [0.472, 0.551]",
          "| 1,877 | 1,189 | 706 | 688 | 0.627 | 0.633 |", "| 1,169 | 623 | 418 | 546 | 0.598 | 0.533 |", "| 1,156 | 724 | 316 | 432 | 0.696 | 0.626 |",
          "| 646 | 297 | 216 | 349 | 0.579 | 0.460 |", "**2,833** | **1,656** | **2,015**", "| 2,678 | 0.559 | 0.196 | 0.290 [0.270, 0.309] | 0.282 |",
          "| 1,096 | 0.488 | 0.220 | 0.303 [0.271, 0.336] | 0.291 |", "| 641 | 0.690 | 0.452 | 0.547 [0.507, 0.582] | 0.431 |",
          "| 235 | 0.141 | 0.115 | 0.126 [0.085, 0.170] | 0.054 |", "**0.323 [0.307, 0.340]**", "| 795 | 0.589 | 0.464 | 0.519 | 0.490 | 0.196 |",
          "| 2,382 | 0.635 | 0.513 | 0.567 | 0.565 | 0.269 |", "| 1,671 | 0.641 | 0.744 | 0.688 | 0.629 | 0.352 |", "0.15148", "0.15151", "0.15200", "0.15987",
          "0.6088", "0.6080", "0.6073", "0.137 to 0.013", "0.217 to 0.198", "0.106 to 0.052", "0.289 to 0.394", "0.494", "63.1%", "0.405", "0.722", "28.5%",
          "88.0%", "4,489", "96.2%", "80.0%", "98.5%", "87%", "34.6 ms", "107.0 ms", "324.4 ms", "313.5 ms", "177.7 ms", "epoch 43", "epoch 63",
          "0.613", "0.604", "0.265", "0.233", "0.584", "0.605", "0.299", "27 of 235", "165 of the 192", "slightly optimistic"]:
    ok = q in rep2
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'}  in final report: {q}")
script = (B / "content.json").read_text()
for q in ["0.069", "0.15", "0.613", "0.605", "0.607", "0.588", "0.623", "0.46", "0.58", "0.23", "0.137", "0.013", "41 percent", "72 percent", "96 percent", "80 percent", "88 percent"]:
    ok = q in script
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'}  in script: {q}")
print("\nALL CLAIMS VERIFIED" if not bad else f"\n{bad} PROBLEM(S)")
raise SystemExit(bool(bad))
