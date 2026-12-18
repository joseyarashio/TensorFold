#!/bin/bash
# Round 3 / Track B: TF_DS_X3GM A/B of cold prefill with tf-dsv41-lanes --profile 2 (round 2's procedure, run_prof.sh).
# usage: run_x3gm_prof.sh TAG REQFILE ARM [nsys]
#   PROFILE=0 drops --profile 2 (needed for requests that decode: lanes --profile 2 fails at the first decode step with
#   cuEventSynchronize CUDA_ERROR_INVALID_VALUE on p20 and x3gm alike; prefill-only max_tokens 1 runs are fine).
#   ARM = ctl  : both ranks out.p20lanes (p20 + round-2 log patch, no x3gm), TF_DS_X3GM unset
#         x3gm0: both ranks out.p21x3gm lanes, TF_DS_X3GM=0 (must equal ctl's token_sha and its tok/s within noise)
#         x3gm : both ranks out.p21x3gm lanes, TF_DS_X3GM=1 (v3)      x3gm2: the same, TF_DS_X3GM=2 (v2)
# Prod (dsv41-rank0 / dsv41-rank1) must already be stopped (docker stop; restore with ~/start-dsv41.sh), and the
# binaries must be on Node2 at the same paths (see X3GM_PORT.md: rsync out.p21x3gm/ and out.p20lanes/ first).
# Results: $X3GM_RESULTS (default ~/.cache/x3gm-prof/results)/raw/<TAG>_<ARM>_rank{0,1}.log
set -uo pipefail
TAG="$1"; REQ="$2"; ARM="$3"; NSYS="${4:-}"
D="${X3GM_RESULTS:-/home/joseyarashio/.cache/x3gm-prof/results}"
mkdir -p "$D/raw"
W=10.100.184.1; HEAD_IP=10.100.184.2; PORT=29620
IMAGE=tensorfold-glm53:v0.6.0
PROF_ARG=" --profile ${PROFILE:-2}"; [ "${PROFILE:-2}" = 0 ] && PROF_ARG=""
MODEL=/home/joseyarashio/models/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-nixlab
CACHE=/home/joseyarashio/.cache/dsv41-1214-rank-cache/tf-ds-rank
KIT=/home/joseyarashio/dsv41-1214-kit
ENGRAM=/home/joseyarashio/dsv41-engram-1214
TMAP=/home/joseyarashio/.cache/dsv41-1017-rank-cache/dsv41_token_map.json
case "$ARM" in
  ctl)   BIN=/home/joseyarashio/TensorFold-dsv41-zig/out.p20lanes/bin/tf-dsv41-lanes; XENV="" ;;
  x3gm0) BIN=/home/joseyarashio/TensorFold-dsv41-zig/out.p21x3gm/bin/tf-dsv41-lanes; XENV="-e TF_DS_X3GM=0" ;;
  x3gm)  BIN=/home/joseyarashio/TensorFold-dsv41-zig/out.p21x3gm/bin/tf-dsv41-lanes; XENV="-e TF_DS_X3GM=1" ;;
  x3gm2) BIN=/home/joseyarashio/TensorFold-dsv41-zig/out.p21x3gm/bin/tf-dsv41-lanes; XENV="-e TF_DS_X3GM=2" ;;
  *) echo "ARM must be ctl, x3gm0, x3gm or x3gm2"; exit 2 ;;
esac
[ -x "$BIN" ] || { echo "missing $BIN"; exit 1; }
ssh -o BatchMode=yes joseyarashio@$W "test -x $BIN && md5sum $BIN" || { echo "missing $BIN on worker"; exit 1; }
[ "$(md5sum < $BIN)" = "$(ssh -o BatchMode=yes joseyarashio@$W "md5sum < $BIN")" ] || { echo "worker binary differs"; exit 1; }
docker ps --format '{{.Names}}' | grep -q '^dsv41-rank0$' && { echo "prod rank0 still running"; exit 1; }
ssh -o BatchMode=yes joseyarashio@$W "docker ps --format '{{.Names}}'" | grep -q '^dsv41-rank1$' && { echo "prod rank1 still running"; exit 1; }
GID_PY=/home/joseyarashio/.cache/dsv41-1017-logs/roce_gid.py
HG="$(python3 $GID_PY rocep1s0f0,roceP2p1s0f0)" || { echo "head GID fail"; exit 1; }
WG="$(ssh -o BatchMode=yes joseyarashio@$W "python3 $GID_PY rocep1s0f1,roceP2p1s0f1")" || { echo "worker GID fail"; exit 1; }
[ "$HG" = "$WG" ] || { echo "GID differ $HG $WG"; exit 1; }
G=$HG; echo "GID $G arm $ARM bin $(md5sum < $BIN | cut -c1-8)"
COMMON_FLAGS="--gpus all --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband -v /home/joseyarashio:/home/joseyarashio --cpuset-cpus=5-9,15-19 --entrypoint /opt/nvidia/nvidia_entrypoint.sh"
ARGS_TAIL="--engram $ENGRAM --token-map $TMAP --vision-bias $KIT/vision/gate_bias_vl.safetensors --pool 2097152 --graphs 1 --side 1 --prefetch 1 --aio 1 --streams 8${PROF_ARG}"
L1="$D/raw/${TAG}_${ARM}_rank1.log"; L0="$D/raw/${TAG}_${ARM}_rank0.log"
ssh -o BatchMode=yes joseyarashio@$W "mkdir -p $D/raw; docker run -d --rm --name dsv41-x3-r1 $COMMON_FLAGS \
  -e TF_DS_REPLAY_FLOOR=1 -e TF_DS_STREAMS=8 -e TF_DS_PROMPT_ALIAS=1 $XENV \
  -e NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 -e NCCL_IB_GID_INDEX=$G -e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e TF_RDMA_GID_INDEX=$G \
  $IMAGE /bin/bash -lc '$BIN $MODEL $CACHE 1 2 $HEAD_IP $PORT $KIT $ARGS_TAIL --rdma rocep1s0f1,roceP2p1s0f1 > $L1 2>&1'"
sleep 2
PRE=""
if [ "$NSYS" = "nsys" ]; then PRE="nsys profile -t cuda-sw --cuda-flush-interval=1000 -o $D/raw/${TAG}_${ARM}_rank0 --force-overwrite true"; fi
docker run -d --rm --name dsv41-x3-r0 $COMMON_FLAGS \
  -e TF_DS_REPLAY_FLOOR=1 -e TF_DS_STREAMS=8 -e TF_DS_PROMPT_ALIAS=1 -e MALLOC_ARENA_MAX=4 $XENV \
  -e TF_RDMA_GID_INDEX=$G -e NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 -e NCCL_IB_GID_INDEX=$G -e NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  -e TENSORFOLD_CUDA_KERNELS=$KIT/aot \
  $IMAGE /bin/bash -lc "$PRE $BIN $MODEL $CACHE 0 2 $HEAD_IP $PORT $KIT --requests $REQ --parallel 1 $ARGS_TAIL --rdma rocep1s0f0,roceP2p1s0f0 > $L0 2>&1"
echo "started $TAG $ARM $(date +%T)"
# wait for both to exit (rank0 exits after its requests; rank1 when rank0 closes the link)
for i in $(seq 1 360); do
  r0=$(docker ps -q -f name=^dsv41-x3-r0$); r1=$(ssh -o BatchMode=yes joseyarashio@$W "docker ps -q -f name=^dsv41-x3-r1$")
  [ -z "$r0" ] && [ -z "$r1" ] && break
  sleep 5
done
echo "done $TAG $ARM $(date +%T)"
grep -ah '"token_sha"' "$L0" | python3 -c 'import sys,json
for l in sys.stdin:
    d=json.loads(l); print(d["name"], d["tokens"], d["token_sha"][:16], d["seconds"])' || true
grep -ah "x3gm\|error" "$L0" "$L1" 2>/dev/null | head -4; exit 0
