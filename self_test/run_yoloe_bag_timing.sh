#!/usr/bin/env bash
# In-node latency of dora_yoloe on the rosbag (3 cameras, 10 Hz): node_ms = batch received -> right before the first publish. Run inside the container.
#   self_test/run_yoloe_bag_timing.sh NAME [KEY=VALUE ...]   keys: SOURCE_PY STEM K WEIGHTS MAX_FRAMES (600) HZ (10) INST_CONF (0.25) PROMPTS_JSON OUT_ROOT BAG
#     OUTPUTS (comma list, default masks,soft_maps; mask_bits alone times the mask-bits path)  DRY_RUN=1
set -euo pipefail
NAME=${1:?usage: run_yoloe_bag_timing.sh NAME [KEY=VALUE ...]}; shift
for kv in "$@"; do export "$kv"; done
: "${STEM:=yoloe26l_top8inst}" "${K:=64}" "${WEIGHTS:=yoloe-26l-seg.pt}" "${MAX_FRAMES:=600}" "${HZ:=10}" "${INST_CONF:=0.25}" "${OUT_ROOT:=/root/colcon_ws/yoloe_dora_smoke}"
: "${BAG:=/root/colcon_ws/bags_old/hound_2026_08_30-17_13_10/hound_2026_08_30-17_13_10_0.mcap}"
REPO=$(cd "$(dirname "$0")/.." && pwd)
RLG=/root/colcon_ws/src/reverse_lexical_grounding
: "${PROMPTS_JSON:=$RLG/configs/prompt_map_26l_top8_v1.json}"
# The 3-camera bag source is an uncommitted change in the main checkout; the praxis branch only has the single-topic one. Use the main checkout's.
: "${SOURCE_PY:=/root/colcon_ws/src/perception_models/scripts/dora_rgb_source}"
export SOURCE_PY REPO RLG PROMPTS_JSON STEM K WEIGHTS INST_CONF BAG HZ MAX_FRAMES OUT=$OUT_ROOT/$NAME
mkdir -p "$OUT"; [ -f "$OUT/config.json" ] && { echo "refusing to reuse $OUT (use a new NAME)"; exit 1; }
python3 - <<'PY'
import json, os, pathlib
e = os.environ
prompts = [p for g in json.load(open(e["PROMPTS_JSON"])).values() for p in g]
d = f"/root/colcon_ws/src/perception_models/data/bench26n/{e['STEM']}"
cfg = dict(prompts=prompts, soft_k=int(e["K"]), yoloe_weights=f"{e['RLG']}/data/weights/{e['WEIGHTS']}", yoloe_trt_encoder=d + "_b3_encoder_fp16.engine",
           yoloe_soft_decoder=d + f"_b3_decoder_k{e['K']}_fp16.engine", inst_conf=float(e["INST_CONF"]), bag_path=e["BAG"],
           bag_color_topics=[f"/camera_{c}/color/image_raw" for c in ("front", "left", "right")], bag_loop=False, input_hz=float(e["HZ"]),
           bag_max_frames=int(e["MAX_FRAMES"]), sink_warmup=50, out_dir=e["OUT"],
           outputs=e.get("OUTPUTS", "masks,soft_maps").split(","))
out = pathlib.Path(e["OUT"]); (out / "config.json").write_text(json.dumps(cfg, indent=1))
t = pathlib.Path(e["REPO"], "self_test", "yoloe_bag_dataflow.yml").read_text()
if "masks" not in cfg["outputs"]:  # time the first output that is sent
    first = cfg["outputs"][0]
    t = t.replace("      - masks\n      - soft_maps\n", "".join(f"      - {o}\n" for o in cfg["outputs"]))
    t = t.replace("      masks:\n        source: yoloe/masks", f"      {first}:\n        source: yoloe/{first}")
for k, v in {"__SOURCE_PY__": e["SOURCE_PY"], "__YOLOE_PY__": e["REPO"] + "/scripts/dora_yoloe", "__SINK_PY__": e["REPO"] + "/self_test/yoloe_timing_sink.py"}.items():
    t = t.replace(k, v)
(out / "dataflow.yml").write_text(t)
PY
echo "config: $OUT/config.json  dataflow: $OUT/dataflow.yml"
[ "${DRY_RUN:-0}" = 1 ] && exit 0
for f in mobileclip_blt.ts mobileclip2_b.ts; do ln -sf $RLG/data/weights/$f "$OUT/$f"; done
export HOUND_SEG_CONFIG=$OUT/config.json PYTHONPATH=$REPO:${PYTHONPATH:-} HF_HUB_OFFLINE=1
cd "$OUT"
dora run "$OUT/dataflow.yml" > "$OUT/run.log" 2>&1 || echo "dora exit $?"
echo "TIMING_DONE" | tee -a "$OUT/run.log"
