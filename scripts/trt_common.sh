#!/usr/bin/env bash
# Shared TensorRT / DLA helpers for perception_models engine builds.
# Source from other scripts:  # shellcheck source=trt_common.sh
#   source "$(cd "$(dirname "$0")" && pwd)/trt_common.sh"
#
# Env:
#   USE_DLA=1|0     Prefer Jetson DLA (default 0; DLA is slower here, see README). Layers that cannot run on DLA
#                   fall back to GPU when --allowGPUFallback is set.
#                   If TensorRT reports num_DLA_cores==0 (e.g. JetPack 7.2 /
#                   L4T R39.2 SBSA stack), DLA is skipped automatically.
#   DLA_CORE=0|1    Which DLA core (Orin has 0 and 1). Default 0.
#   USE_DLA_DYNAMIC=1|0
#                   Also pass DLA flags for engines with dynamic shapes
#                   (NanoSAM batch profiles). Default 1. Set 0 if trtexec
#                   rejects DLA+dynamic on your JetPack.
#
# Populates:
#   TRTEXEC         path to trtexec
#   TRT_DLA_FLAGS   bash array of extra flags (may be empty)
#   TRT_NUM_DLA_CORES  last probed count (empty until configure_trt_dla_flags)

resolve_trtexec() {
  TRTEXEC="$(command -v trtexec || true)"
  if [[ -z "${TRTEXEC}" && -x /usr/src/tensorrt/bin/trtexec ]]; then
    TRTEXEC=/usr/src/tensorrt/bin/trtexec
  fi
  if [[ -z "${TRTEXEC}" ]]; then
    echo "trtexec not found (install TensorRT / use mushr_jazzy)" >&2
    return 1
  fi
}

# Probe Builder.num_DLA_cores (TensorRT API). Returns count on stdout, or 0 on error.
probe_trt_num_dla_cores() {
  python3 - <<'PY' 2>/dev/null || echo 0
import tensorrt as trt
logger = trt.Logger(trt.Logger.ERROR)
builder = trt.Builder(logger)
print(int(builder.num_DLA_cores))
PY
}

# Args: optional "dynamic" if this engine uses --min/opt/maxShapes.
configure_trt_dla_flags() {
  local kind="${1:-static}"
  TRT_DLA_FLAGS=()
  local use_dla="${USE_DLA:-0}"
  if [[ "${use_dla}" != "1" ]]; then
    echo "[trt] GPU only (USE_DLA=${use_dla})"
    return 0
  fi
  if [[ "${kind}" == "dynamic" && "${USE_DLA_DYNAMIC:-1}" != "1" ]]; then
    echo "[trt] GPU only for dynamic shapes (USE_DLA_DYNAMIC=0)"
    return 0
  fi

  TRT_NUM_DLA_CORES="$(probe_trt_num_dla_cores)"
  TRT_NUM_DLA_CORES="${TRT_NUM_DLA_CORES%%[^0-9]*}"
  TRT_NUM_DLA_CORES="${TRT_NUM_DLA_CORES:-0}"
  if [[ "${TRT_NUM_DLA_CORES}" -le 0 ]]; then
    echo "[trt] TensorRT reports 0 DLA cores — building GPU FP16"
    echo "[trt] (JetPack 7.2 / L4T R39.2: DLA not wired into TRT yet; cuDLA may still see HW)"
    return 0
  fi

  local core="${DLA_CORE:-0}"
  if ! [[ "${core}" =~ ^[0-9]+$ ]]; then
    echo "[trt] invalid DLA_CORE=${core}; using 0" >&2
    core=0
  fi
  if [[ "${core}" -ge "${TRT_NUM_DLA_CORES}" ]]; then
    echo "[trt] DLA_CORE=${core} >= num_DLA_cores=${TRT_NUM_DLA_CORES}; using 0" >&2
    core=0
  fi
  echo "[trt] DLA core ${core}/${TRT_NUM_DLA_CORES} + allowGPUFallback (${kind} engine)"
  TRT_DLA_FLAGS=(--useDLACore="${core}" --allowGPUFallback --adjustForDLA)
}

# TensorRT 11 dropped --fp16. Engines are strongly typed, so DLA needs an FP16 ONNX.
configure_trt_precision_flags() {
  TRT_PREC_FLAGS=(--fp16)
  if ! "${TRTEXEC}" --help 2>&1 | grep -q -- '--fp16'; then
    TRT_PREC_FLAGS=()
    echo "[trt] no --fp16 in this trtexec; building a strongly typed FP16 ONNX"
  fi
}

_onnx_fp16() {
  python3 - "$1" "$2" <<'PY'
import sys
import onnx
from onnx import TensorProto, helper
from onnxconverter_common import float16

model = float16.convert_float_to_float16(onnx.load(sys.argv[1]), keep_io_types=False)
graph = model.graph
init_names = {item.name for item in graph.initializer}
# Keep the original input/output names. The fp16 body hangs off a cast.
for value in list(graph.output):
    if value.type.tensor_type.elem_type != TensorProto.FLOAT16:
        continue
    name = value.name
    internal = name + "_fp16"
    for node in graph.node:
        for index, out in enumerate(node.output):
            if out == name:
                node.output[index] = internal
    value.type.tensor_type.elem_type = TensorProto.FLOAT
    graph.node.append(helper.make_node("Cast", [internal], [name], to=TensorProto.FLOAT))
input_casts = []
for value in list(graph.input):
    if value.name in init_names:
        continue
    if value.type.tensor_type.elem_type != TensorProto.FLOAT16:
        continue
    name = value.name
    internal = name + "_fp16"
    for node in graph.node:
        for index, inp in enumerate(node.input):
            if inp == name:
                node.input[index] = internal
    value.type.tensor_type.elem_type = TensorProto.FLOAT
    input_casts.append(helper.make_node("Cast", [name], [internal], to=TensorProto.FLOAT16))
for node in reversed(input_casts):
    graph.node.insert(0, node)
# The converter leaves an explicit Cast-to-float in front of some convs
# while flipping the weights to fp16. Point those casts at fp16.
init_dtype = {item.name: item.data_type for item in graph.initializer}
users = {}
for node in graph.node:
    for name in node.input:
        users.setdefault(name, []).append(node)
for node in graph.node:
    if node.op_type != "Cast":
        continue
    attr = next((item for item in node.attribute if item.name == "to"), None)
    if attr is None or attr.i != TensorProto.FLOAT:
        continue
    fed = users.get(node.output[0], [])
    if fed and all(
        any(init_dtype.get(name) == TensorProto.FLOAT16 for name in user.input)
        for user in fed
    ):
        attr.i = TensorProto.FLOAT16
# Bool/float masks stay float32 while their math partner was converted to fp16.
try:
    inferred = onnx.shape_inference.infer_shapes(model)
except Exception as exc:
    print("[trt] shape inference skipped:", exc)
else:
    typed = {}
    ig = inferred.graph
    for value in list(ig.input) + list(ig.value_info) + list(ig.output):
        typed[value.name] = value.type.tensor_type.elem_type
    for item in ig.initializer:
        typed[item.name] = item.data_type
    users = {}
    for node in graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    for node in graph.node:
        if node.op_type != "Cast" or not node.output:
            continue
        attr = next((item for item in node.attribute if item.name == "to"), None)
        if attr is None or attr.i != TensorProto.FLOAT:
            continue
        fed = users.get(node.output[0], [])
        if not fed:
            continue
        def _partner_half(user, cast_out=node.output[0]):
            others = [typed.get(name) for name in user.input if name and name != cast_out]
            return TensorProto.FLOAT16 in others and TensorProto.FLOAT not in others
        if all(_partner_half(user) for user in fed):
            attr.i = TensorProto.FLOAT16
onnx.save(model, sys.argv[2])
print("[trt] wrote", sys.argv[2], "fp16 body, fp32 io")
PY
}

# run_trtexec <onnx> <engine> [extra trtexec args...]
# configure_trt_dla_flags must already have run.
run_trtexec() {
  local onnx="$1" engine="$2"
  shift 2
  configure_trt_precision_flags
  local use="${onnx}"
  if [[ ${#TRT_PREC_FLAGS[@]} -eq 0 ]]; then
    use="${onnx%.onnx}.fp16.onnx"
    _onnx_fp16 "${onnx}" "${use}"
  fi
  if "${TRTEXEC}" --onnx="${use}" --saveEngine="${engine}" \
      "${TRT_PREC_FLAGS[@]}" "${TRT_DLA_FLAGS[@]}" "$@"; then
    return 0
  fi
  if [[ ${#TRT_DLA_FLAGS[@]} -eq 0 ]]; then
    return 1
  fi
  echo "[trt] DLA build failed; retrying GPU-only"
  TRT_DLA_FLAGS=()
  "${TRTEXEC}" --onnx="${use}" --saveEngine="${engine}" "${TRT_PREC_FLAGS[@]}" "$@"
}
