"""Experiment registry for the Kaggle runs. One place defines every recipe so the notebook,
the local tests and the report all agree. Lists refer to data/processed/kaggle_pack/lists/<name>.txt.

Recipes marked `reproduces` copy the local M1 recipe exactly (same list, imgsz, epochs, batch,
patience, optimizer auto, cos_lr, close_mosaic 5); only the device (CUDA) and AMP (on) differ.
"""
COMMON = dict(optimizer="auto", cos_lr=True, close_mosaic=5)

EXPERIMENTS = {
    # ---------- Phase A: reproduction + ablations on Czech+India (test: test_ci) ----------
    "A0_baseline512": dict(model="yolo11n.pt", train="baseline_train", val="val_ci", imgsz=512, epochs=25,
                           batch=16, patience=10, reproduces="models/yolo11n_rdd.pt (baseline)"),
    "A1_baseline512_e60": dict(model="yolo11n.pt", train="baseline_train", val="val_ci", imgsz=512, epochs=60,
                               batch=16, patience=15, question="schedule: does training longer explain the gain? (audit M2)"),
    "A4_full640_rfs": dict(model="yolo11n.pt", train="full_train_rfs", val="val_ci", imgsz=640, epochs=60,
                           batch=8, patience=15, reproduces="models/yolo11n_rdd_full640.pt (deployed)"),
    "A5_full640_norfs": dict(model="yolo11n.pt", train="full_train_unique", val="val_ci", imgsz=640, epochs=60,
                             batch=8, patience=15, question="repeat-factor sampling: effect at fixed data/res/epochs"),
    # optional fillers of the one-factor chain (run only if the schedule allows)
    "A2_full512_norfs": dict(model="yolo11n.pt", train="full_train_unique", val="val_ci", imgsz=512, epochs=60,
                             batch=16, patience=15, question="data effect at 512 (optional)"),
    "A3_full512_rfs": dict(model="yolo11n.pt", train="full_train_rfs", val="val_ci", imgsz=512, epochs=60,
                           batch=16, patience=15, question="RFS at 512 / resolution effect vs A4 (optional)"),
    # ---------- Phase B: + Japan (test: test_ci AND test_japan) ----------
    "B1_japan640_rfs": dict(model="yolo11n.pt", train="japan_train_rfs", val="val_ci_japan", imgsz=640, epochs=80,
                            batch=16, patience=20, question="does Japanese data improve Czech/India and Japan?"),
    "B1u_japan640_norfs": dict(model="yolo11n.pt", train="japan_train_unique", val="val_ci_japan", imgsz=640,
                               epochs=80, batch=16, patience=20, question="RFS still needed with more data? (optional)"),
    "B3_japan768_rfs": dict(model="yolo11n.pt", train="japan_train_rfs", val="val_ci_japan", imgsz=768, epochs=80,
                            batch=16, patience=20, question="768 vs 640 (optional)"),
    # Czech+India-only control with B1's exact configuration (batch 16, 80 ep, patience 20, RFS, 640,
    # same checkpoint-selection set val_ci_japan): B1 - A6 isolates the effect of the Japanese training data.
    "A6_ci640_b1cfg": dict(model="yolo11n.pt", train="full_train_rfs", val="val_ci_japan", imgsz=640, epochs=80,
                           batch=16, patience=20, question="control for B1: same recipe, Czech+India data only"),
    # ---------- Phase C: capacity / architecture, only if B justifies it ----------
    "C1_japan640_11s": dict(model="yolo11s.pt", train="japan_train_rfs", val="val_ci_japan", imgsz=640, epochs=80,
                            batch=16, patience=20, question="capacity with 3x more data", conditional=True),
    "C3_japan640_26n": dict(model="yolo26n.pt", train="japan_train_rfs", val="val_ci_japan", imgsz=640, epochs=80,
                            batch=16, patience=20, question="different (NMS-free) architecture", conditional=True,
                            note="yolo26n.pt is downloaded by Ultralytics on Kaggle (internet on); XAI needs adaptation"),
}
for v in EXPERIMENTS.values():
    for k, d in COMMON.items():
        v.setdefault(k, d)

# ---------- Session 3+: + United States (China MotorBike is reserved as the unseen-country test) ----------
for _rfs, _lst in (("rfs", "b2_train_rfs"), ("norfs", "b2_train_unique")):
    EXPERIMENTS[f"B2_us640_{_rfs}"] = dict(model="yolo11n.pt", train=_lst, val="val_b2", imgsz=640, epochs=80, batch=16,
                                          patience=20, question="does US data add to Japan+Czech+India?", **COMMON)
    EXPERIMENTS[f"C1_us640_11s_{_rfs}"] = dict(model="yolo11s.pt", train=_lst, val="val_b2", imgsz=640, epochs=80, batch=16,
                                               patience=20, question="capacity (YOLO11s) with the expanded data", **COMMON)
    EXPERIMENTS[f"B3_us768_{_rfs}"] = dict(model="yolo11n.pt", train=_lst, val="val_b2", imgsz=768, epochs=80, batch=16,
                                          patience=20, question="768 px with the expanded data", **COMMON)

# Test lists every finished run is evaluated on (inference imgsz = training imgsz); lists missing from the
# attached data are skipped (Session 1/2 data has only test_ci and test_japan).
TEST_LISTS = ["test_ci", "test_japan", "test_us", "test_unseen_cm"]
