#!/bin/zsh
# Usage: run_full.sh [resume]
# Full full640 run with automatic resume from last.pt if the process crashes (max 3 resumes).
# Does not touch the baseline: all paths come from ml/experiments/full640/config.yaml.
cd "$(dirname "$0")/../../.." || exit 1
source .venv/bin/activate
export ROADDAMAGE_CONFIG_DIR=ml/experiments/full640
LOG=outputs/experiments/full640/train.log
NAME=yolo11n_rdd_full640
LAST=outputs/experiments/full640/runs/$NAME/weights/last.pt
echo "[run_full] start $(date)" >> $LOG
if [ "$1" = "resume" ]; then
  echo "[run_full] manual resume from last.pt $(date)" >> $LOG
  python ml/train.py --model yolo11n --name $NAME --resume >> $LOG 2>&1
else
  python ml/train.py --model yolo11n --name $NAME --epochs 60 --imgsz 640 --batch 8 >> $LOG 2>&1
fi
rc=$?
for i in 1 2 3; do
  [ $rc -eq 0 ] && break
  [ -f $LAST ] || break
  echo "[run_full] exit $rc, resuming from last.pt (attempt $i) $(date)" >> $LOG
  python ml/train.py --model yolo11n --name $NAME --resume >> $LOG 2>&1
  rc=$?
done
echo "[run_full] finished rc=$rc $(date)" >> $LOG
exit $rc
