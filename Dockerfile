# Replication image for "Learning to Singulate Layers of Cloth using Tactile Feedback"
# (Tirumala, Weng, Seita, Kroemer, Temel, Held; IROS 2022) -- ReSkin kNN classifier code.
#
# Build (streams the authors' 4.9 GB Google Drive tarball once and keeps only the
# per-episode reskin_data_cmd.csv files, a few MB):
#   docker build --progress=plain -t osrr/danieltakeshi__cloth_reskin:demo .
# Run the demo (CPU only, ~1-2 min): 100-fold kNN evaluation as in the paper (Sec. VI-A),
# then --train_all model export and reload:
#   docker run --rm --name osrr_cloth_reskin osrr/danieltakeshi__cloth_reskin:demo
# Options: -e DEMO_FOLDS=10  -e DEMO_METHOD=knn|rf|lr|svm  -e DEMO_MIN_ACC=0.75
# Run the upstream script directly:
#   docker run --rm osrr/danieltakeshi__cloth_reskin:demo python scripts/reskin_classify.py --method knn --n_folds 100

# ---- stage 1: fetch dataset (CSV only) ----
FROM python:3.8-slim AS data
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY docker/fetch_data.sh /tmp/fetch_data.sh
RUN bash /tmp/fetch_data.sh /data/seita/tactile_cloth

# ---- stage 2: runtime ----
FROM python:3.8-slim
# Versions of early 2022 (README: conda python=3.8 + pip scikit-learn/matplotlib/opencv).
RUN pip install --no-cache-dir numpy==1.22.4 scipy==1.8.1 scikit-learn==1.0.2 \
        joblib==1.1.0 matplotlib==3.5.2 opencv-python-headless==4.5.5.64
# Upstream hardcodes HEAD='/data/seita/tactile_cloth' in scripts/reskin_classify.py.
COPY --from=data /data/seita/tactile_cloth /data/seita/tactile_cloth
COPY . /opt/cloth_reskin
COPY docker/run_demo.sh docker/load_and_predict.py /opt/demo/
ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1
WORKDIR /opt/cloth_reskin
CMD ["bash", "/opt/demo/run_demo.sh"]
