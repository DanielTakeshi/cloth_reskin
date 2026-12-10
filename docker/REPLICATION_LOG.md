---
venue: IROS
year: 2022
repo: DanielTakeshi__cloth_reskin
url: https://github.com/DanielTakeshi/cloth_reskin
commit: 90c2f4b
paper: Learning to Singulate Layers of Cloth using Tactile Feedback
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.sh, docker/run_demo.sh, docker/load_and_predict.py
base_image: python:3.8-slim
gpu_required: "no"
data: downloaded authors' ReSkin dataset (4.9 GB tar.gz streamed at build time; only 66 reskin_data_cmd.csv files kept, 8.4 MB)
demo: paper's kNN layer classifier, 100-fold episode-split evaluation + --train_all export + joblib reload/predict
run_command: docker build --progress=plain -t osrr/danieltakeshi__cloth_reskin:demo . && docker run --rm --name osrr_cloth_reskin osrr/danieltakeshi__cloth_reskin:demo
result: success
result_detail: "kNN 100 folds: Avg Balanced Acc 0.8357 +/- 0.06 (identical to README / paper 0.84 +/- 0.06, same confusion matrix); train_all model size 18838 as in README"
fixes: data path hardcoded to /data/seita/tactile_cloth -> dataset placed at that path in the image; 4.9 GB tarball streamed through tar keeping only CSVs; opencv-python-headless instead of opencv-python; pinned early-2022 numpy/sklearn
image_size: 670 MB
build_minutes: 10
work_minutes: 25
date: "2026-12-04"
---

## Summary

The repository holds the offline ReSkin classification code of the IROS 2022 paper (the robot code is in a separate repo). A classical kNN (k=10, distance-weighted, sklearn) predicts how many cloth layers (0-3) the gripper holds from 15 magnetometer readings. This is not neural-network training, so it is in scope. The Docker image builds with the authors' released dataset baked in (CSV files only). The default run reproduces the paper's 100-fold result exactly: **0.8357 +/- 0.06** balanced accuracy, with a confusion matrix that matches the README digit for digit. CPU only, about 28 s.

## Repository

- `scripts/reskin_classify.py`: entry point (`--method knn|rf|lr|svm`, `--n_folds`, `--train_all`, `--seed`). The dataset path `HEAD='/data/seita/tactile_cloth'` is hardcoded.
- `scripts/reskin_utils.py`: loads `reskin_data_cmd.csv` for each episode, splits train/test by episode, and fits a StandardScaler.
- Data: `finetune_noisymanual_clean.tar.gz` on Google Drive (4.9 GB, mostly rosbags `data.bag` of about 160 MB each, plus videos). The classifier reads only `reskin_data_cmd.csv`.
- No Dockerfile, no tests, no ROS.

## Steps

1. Read the README and both scripts. The README documents the expected 100-fold output.
2. Checked the Google Drive link. It still works (the virus-scan interstitial is bypassed with `confirm=t` on drive.usercontent.google.com).
3. `docker/fetch_data.sh`: `curl ... | tar -xz --wildcards --no-anchored '*reskin_data_cmd.csv' '*config.yaml'`. It streams the 4.9 GB tarball and keeps only the small files, so the data kept on disk is 8.4 MB. It runs in a separate `data` build stage. This took about 9 minutes, all of it download time.
4. `Dockerfile` runtime stage: python:3.8-slim (the README uses a python 3.8 conda env), with numpy 1.22.4, scipy 1.8.1, scikit-learn 1.0.2, joblib 1.1.0, matplotlib 3.5.2, opencv-python-headless 4.5.5.64 (cv2 is imported but unused for CSV data). The data is copied to the hardcoded `/data/seita/tactile_cloth`, so no upstream file is edited.
5. `docker/run_demo.sh`: runs (1) `--method knn --n_folds 100`, (2) `--train_all`, which writes the clf and scaler joblib files, and (3) `docker/load_and_predict.py`, which reloads the joblib files as the README describes and classifies one episode per class. It prints PASS if the mean balanced accuracy is at least 0.75.
6. The first build and the first run both worked. No errors.

## Result

```
[demo] step 1: knn, 100 folds
Done over 100 different folds!
Elapsed Time (seconds): 25.536
Avg Balanced Acc: 0.8357 +/- 0.06
Avg confusion matrix:
[[2643.01    0.      0.      0.  ]
 [   0.04  533.19    0.01    0.69]
 [  16.26    1.81  462.04   53.4 ]
 [  68.42  136.63   73.8   255.6 ]]
Class 0 avg acc: 264301 / 264301 = 1.000
Class 1 avg acc: 53319 / 53393 = 0.999
Class 2 avg acc: 46204 / 53351 = 0.866
Class 3 avg acc: 25560 / 53445 = 0.478
[demo] step 2: knn --train_all
Train (X,Y): (18838, 15), (18838, 1)
Look at: results/clf_knn_alldata_size_18838_nclasses_4.joblib and results/scaler_knn_alldata_size_18838_nclasses_4.joblib
[demo] step 3: reload saved model and predict
  class 0 episode 2022-02-25-01-40-58_attempt0: 440 samples, labels [0], train-set acc 1.000
  ...
[demo] RESULT: PASS (knn avg balanced acc 0.8357 over 100 folds; paper: 0.84 +/- 0.06)
```

All values are identical to the README's reference output (seed 1), including the model size of 18838.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/DanielTakeshi__cloth_reskin.git
cd DanielTakeshi__cloth_reskin
docker build --progress=plain -t osrr/danieltakeshi__cloth_reskin:demo .
docker run --rm --name osrr_cloth_reskin osrr/danieltakeshi__cloth_reskin:demo
# other classifiers / fewer folds:
docker run --rm -e DEMO_METHOD=rf -e DEMO_FOLDS=10 osrr/danieltakeshi__cloth_reskin:demo
```


## Limitations / notes

- Only the offline classifier is replicated. The closed-loop robot experiments (cloth singulation success rates) need the physical robot and ReSkin hardware, and they live in a separate repo.
- Each build downloads about 4.9 GB from Google Drive. Only 8.4 MB is kept, and the layer is cached after the first build. If Google Drive quota or link rot breaks the download, the build fails at the `data` stage.
- The classifier is sklearn kNN. "Training" it is a fit taking a few seconds, not neural-network training.
- No GPU path or GPU need.
