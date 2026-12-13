# Do not cite the v1 XAI deletion results

Files: `yolo11n_rdd/xai_faithfulness.json`, `yolo11n_rdd/xai_deletion_test.csv`,
`yolo11n_rdd_full640/xai_faithfulness.json`, `yolo11n_rdd_full640/xai_deletion_test.csv`.

They are kept unchanged as a record, but they are invalid. The v1 deletion step thresholded
with `np.quantile(heatmap, 1 - k)` and deleted `heatmap >= threshold`. The Grad-CAM (HiResCAM)
maps are ~95% exact zeros, so the threshold was 0 and the **whole image** was greyed out. This
explains the "detection removed in 100% of cases" result.

Corrected results: `<model>/xai_v2/summary.json` (from `ml/evaluate_explainability.py`, v2).
Explanation: `docs/AUDIT_RESPONSE.md` §2.1.
