#!/bin/bash
# Round 3 / Track B: TF_DS_X3GM's kernel parity + speed on one GPU (tf-dsv41-x3gm-check), real rank-0 experts.
# Needs the GPU to itself: run only with prod stopped (docker stop dsv41-rank0; restore with ~/start-dsv41.sh).
# usage: run_x3gm_check.sh [OUT.jsonl] [extra args, e.g. --layers 0,18,23 --rows 512,2048,4096 --reps 5 --mtp 1]
set -uo pipefail
OUT="${1:-/home/joseyarashio/.cache/x3gm-prof/results/x3gm_check_$(date +%Y%m%d_%H%M).jsonl}"; shift || true
mkdir -p "$(dirname "$OUT")"
BIN=/home/joseyarashio/TensorFold-dsv41-zig/out.p21x3gm/bin/tf-dsv41-x3gm-check
MODEL=/home/joseyarashio/models/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-nixlab
CACHE=/home/joseyarashio/.cache/dsv41-1214-rank-cache/tf-ds-rank
KIT=/home/joseyarashio/dsv41-1214-kit
docker ps --format '{{.Names}}' | grep -q '^dsv41-rank0$' && { echo "prod rank0 is running: stop it first"; exit 1; }
# routed K2 6 (layer 0, 23), K2 4 (18), the shared expert K2 10 (0) / 8 (18, 23); MTP K2 8 with --mtp 1
docker run --rm --name dsv41-x3-check --gpus all --ipc host -v /home/joseyarashio:/home/joseyarashio \
  --entrypoint /opt/nvidia/nvidia_entrypoint.sh tensorfold-glm53:v0.6.0 \
  /bin/bash -lc "$BIN $MODEL $CACHE $KIT --rank 0 --layers 0,18,23 --rows 512,2048,4096 --reps 5 --mtp 1 $* 2>&1" | tee "$OUT"
echo "exit ${PIPESTATUS[0]} -> $OUT"
