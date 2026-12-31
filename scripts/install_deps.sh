#!/usr/bin/env bash
# Python packages of the YOLOE node and of its engine build. torch and TensorRT come with the Jetson's image.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# dora: one version for Python and C++ (hound_core/scripts/build_hound_stack.sh builds the C++ library of 0.5.0).
# pyarrow 20+ wheels require NumPy 2; this image's cv_bridge is built against NumPy 1.26.
python3 -m pip install 'dora-rs-cli==0.5.0' 'dora-rs==0.5.0' 'pyarrow==19.0.1' ultralytics onnx onnxconverter-common

python3 -c "import tensorrt, torch; assert torch.cuda.is_available()" ||
  { echo "[perception_models] ERROR: YOLOE needs torch with CUDA and Jetson's TensorRT package"; exit 1; }
echo "[perception_models] done. Engines: bash ${ROOT}/scripts/build_yoloe_soft_engines.sh yoloe-26l-seg.pt"
