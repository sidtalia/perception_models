#!/usr/bin/env bash
# End-to-end smoke test of dora_yoloe on 3 still images (camera_frame path), with a prompt change at run time. Run inside the container.
#   self_test/run_yoloe_smoke.sh NAME [KEY=VALUE ...]     keys: STEM (yoloe26l_top8inst) K (16) WEIGHTS FRAMES (60) OUT_ROOT  DRY_RUN=1
set -euo pipefail
NAME=${1:?usage: run_yoloe_smoke.sh NAME [KEY=VALUE ...]}; shift
for kv in "$@"; do export "$kv"; done
: "${STEM:=yoloe26l_top8inst}" "${K:=16}" "${WEIGHTS:=yoloe-26l-seg.pt}" "${FRAMES:=60}" "${OUT_ROOT:=/root/colcon_ws/yoloe_dora_smoke}"
REPO=$(cd "$(dirname "$0")/.." && pwd)
RLG=/root/colcon_ws/src/reverse_lexical_grounding
ENG=/root/colcon_ws/src/perception_models/data/bench26n/$STEM   # engines are not in git; they live in the main checkout
OUT=$OUT_ROOT/$NAME; mkdir -p "$OUT"
[ -f "$OUT/config.json" ] && { echo "refusing to reuse $OUT (use a new NAME)"; exit 1; }
cat > "$OUT/config.json" <<JSON
{"prompts": ["person", "tree", "building", "stairs"], "soft_k": $K, "yoloe_weights": "$RLG/data/weights/$WEIGHTS",
 "yoloe_trt_encoder": "${ENG}_b3_encoder_fp16.engine", "yoloe_soft_decoder": "${ENG}_b3_decoder_k${K}_fp16.engine",
 "inst_conf": 0.05, "camera_inputs": ["image_front", "image_left", "image_right"], "smoke_images": "$RLG/data/nav_1hz/*/*/*.jpg", "smoke_frames": $FRAMES}
JSON
sed -e "s#__SOURCE_PY__#$REPO/self_test/yoloe_smoke_source.py#" -e "s#__YOLOE_PY__#$REPO/scripts/dora_yoloe#" -e "s#__SINK_PY__#$REPO/self_test/yoloe_smoke_sink.py#" "$REPO/dora/yoloe_dataflow.yml" > "$OUT/dataflow.yml"
echo "config: $OUT/config.json  dataflow: $OUT/dataflow.yml"
[ "${DRY_RUN:-0}" = 1 ] && exit 0
for f in mobileclip_blt.ts mobileclip2_b.ts; do ln -sf $RLG/data/weights/$f "$OUT/$f"; done  # ultralytics looks for these in the working dir
export HOUND_SEG_CONFIG=$OUT/config.json PYTHONPATH=$REPO:${PYTHONPATH:-} HF_HUB_OFFLINE=1
cd "$OUT"
dora run "$OUT/dataflow.yml" > "$OUT/run.log" 2>&1 || echo "dora exit $?"
echo "SMOKE_DONE" | tee -a "$OUT/run.log"
