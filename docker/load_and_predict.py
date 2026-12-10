"""Reload the --train_all kNN + scaler (.joblib) as the README describes and classify episodes."""
import glob
import os
import sys

import numpy as np
from joblib import load

sys.path.insert(0, "/opt/cloth_reskin/scripts")
import reskin_classify as RC  # noqa: E402  (only for its CLASSES paths)
import reskin_utils as U  # noqa: E402

clf_f = sorted(glob.glob("results/clf_*_alldata_*.joblib"))[-1]
scl_f = clf_f.replace("clf_", "scaler_", 1)
clf, scaler = load(clf_f), load(scl_f)
print(f"loaded {os.path.basename(clf_f)} and {os.path.basename(scl_f)}")
ok = True
for k in sorted(RC.CLASSES):
    epi = sorted(os.listdir(RC.CLASSES[k]))[0]
    X, Y = U.get_data_XY_new(os.path.join(RC.CLASSES[k], epi))
    pred = clf.predict(scaler.transform(X))
    acc = float(np.mean(pred == Y.ravel()))
    print(f"  class {k} episode {epi}: {len(Y)} samples, labels {np.unique(Y).astype(int).tolist()}, "
          f"train-set acc {acc:.3f}")
    ok &= acc > 0.9  # model was fit on these samples
sys.exit(0 if ok else 1)
