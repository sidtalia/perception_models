#!/usr/bin/env bash
# FP16 TensorRT engines of dora_yoloe, from the YOLOE weights: one encoder per batch, one decoder per (batch, prompts).
# The defaults make the two engines that hound_core/config/SSoT.yaml names (yoloe.encoder, yoloe.decoder).
#   bash scripts/build_yoloe_soft_engines.sh yoloe-26l-seg.pt [data_dir]
# Env: STEM=yoloe26l_top8inst  BATCHES="3" (cameras)  KS="64" (prompts)  SKIP_EXPORT=1 reuses the ONNX files
set -euo pipefail
HOUND_SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
source "${HOUND_SCRIPTS}/trt_common.sh"
WEIGHTS="${1:?weights, e.g. yoloe-26l-seg.pt}"
DATA="${2:-${HOUND_SCRIPTS}/../data/bench26n}"
STEM="${STEM:-yoloe26l_top8inst}"
resolve_trtexec
configure_trt_dla_flags static
for B in ${BATCHES:-3}; do
  S="${DATA}/${STEM}_b${B}"
  if [[ "${SKIP_EXPORT:-0}" != 1 ]]; then
    python3 "${HOUND_SCRIPTS}/export_yoloe_soft_onnx.py" --weights "${WEIGHTS}" --stem "${STEM}_b${B}" --batch "${B}" --topn 8 --instances --data-dir "${DATA}"
  fi
  echo "=== encoder b${B} ==="
  run_trtexec "${S}_encoder.onnx" "${S}_encoder_fp16.engine" --skipInference
  for K in ${KS:-64}; do
    echo "=== decoder b${B} k${K} ==="
    "${TRTEXEC}" --onnx="${S}_decoder.fp16.onnx" --saveEngine="${S}_decoder_k${K}_fp16.engine" "${TRT_DLA_FLAGS[@]}" --skipInference \
      --minShapes="pe:1x${K}x512" --optShapes="pe:1x${K}x512" --maxShapes="pe:1x${K}x512"
  done
done
