#!/usr/bin/env bash
# Headless demo of the paper's ReSkin layer classifier (Tirumala et al., IROS 2022).
# Runs the authors' scripts/reskin_classify.py unmodified on the released dataset
# (baked into the image at /data/seita/tactile_cloth, the path hardcoded upstream):
#   1. kNN (k=10, distance-weighted) evaluated over DEMO_FOLDS random 80/20 episode splits
#      -> "Avg Balanced Acc" (paper Sec. VI-A reports 0.84 +/- 0.06 over 100 folds)
#   2. --train_all: fit one kNN on all data and save clf/scaler .joblib (deployment model)
#   3. reload the saved .joblib files and classify a few episodes as a sanity check.
# Prints "[demo] RESULT: PASS|FAIL". Env: DEMO_FOLDS [100] DEMO_METHOD [knn]
#   DEMO_MIN_ACC [0.75] (pass threshold on the mean balanced accuracy)
set -uo pipefail
FOLDS="${DEMO_FOLDS:-100}"
METHOD="${DEMO_METHOD:-knn}"
MIN_ACC="${DEMO_MIN_ACC:-0.75}"
cd /opt/cloth_reskin
mkdir -p results
LOG=/tmp/classify.log

echo "[demo] step 1: ${METHOD}, ${FOLDS} folds"
python scripts/reskin_classify.py --method "${METHOD}" --n_folds "${FOLDS}" > "${LOG}" 2>&1
rc=$?
sed -n '/Done over/,$p' "${LOG}"
[ $rc -eq 0 ] || { tail -30 "${LOG}"; echo "[demo] RESULT: FAIL (classify rc=$rc)"; exit 1; }
acc=$(grep -oP 'Avg Balanced Acc: \K[0-9.]+' "${LOG}")

echo "[demo] step 2: ${METHOD} --train_all"
python scripts/reskin_classify.py --method "${METHOD}" --train_all 2>&1 | grep -E 'Train \(X,Y\)|Look at' || true
ls results/*.joblib >/dev/null 2>&1 || { echo "[demo] RESULT: FAIL (no joblib saved)"; exit 1; }

echo "[demo] step 3: reload saved model and predict"
python /opt/demo/load_and_predict.py || { echo "[demo] RESULT: FAIL (reload)"; exit 1; }

if python -c "import sys; sys.exit(0 if float('${acc}') >= float('${MIN_ACC}') else 1)"; then
  echo "[demo] RESULT: PASS (${METHOD} avg balanced acc ${acc} over ${FOLDS} folds; paper: 0.84 +/- 0.06)"
else
  echo "[demo] RESULT: FAIL (avg balanced acc ${acc} < ${MIN_ACC})"; exit 1
fi
