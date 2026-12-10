#!/usr/bin/env bash
# Streams the authors' ReSkin dataset (finetune_noisymanual_clean.tar.gz, 4.9 GB on
# Google Drive, mostly rosbags and videos) and keeps ONLY what reskin_classify.py reads:
# the per-episode reskin_data_cmd.csv (plus config.yaml for reference). Nothing big is
# written to disk: the tarball is piped straight into tar.
# Usage: fetch_data.sh <dest_dir>   (creates <dest_dir>/finetune_noisymanual_clean/...)
set -euo pipefail
DEST="${1:-/data/seita/tactile_cloth}"
FILE_ID="1UEbsFz4v04cDbgAH9a4J8-sZPPXos02z"
URL="https://drive.usercontent.google.com/download?id=${FILE_ID}&export=download&confirm=t"
mkdir -p "${DEST}"
echo "[fetch] streaming ${URL} -> ${DEST} (CSV/YAML only)"
curl -fsSL --retry 5 --retry-delay 10 "${URL}" \
  | tar -xz -C "${DEST}" --wildcards --no-anchored '*reskin_data_cmd.csv' '*config.yaml'
n=$(find "${DEST}" -name reskin_data_cmd.csv | wc -l)
echo "[fetch] extracted ${n} episodes ($(du -sh "${DEST}" | cut -f1))"
[ "${n}" -gt 0 ]
