# perception_models

YOLOE-26 (open-vocabulary detection and masks) as a dora node for HOUND, with its message format and TensorRT engines.

The robot starts it from `hound_core` (`hound_dora start`, block `yoloe:` in `config/SSoT.yaml`). The node takes the frames of three cameras and sends `mask_bits`: one 64-bit word per pixel, one bit per prompt, plus an instance word for people and vehicles. `hound_mapping` puts the bits in its map and tracks the objects.

| Path | |
|---|---|
| `perception_models/dora_yoloe.py` | the node: inputs, outputs and settings are in its docstring |
| `perception_models/dora_io.py` | the message format, also used by `hound_mapping` and `composite_sensing` |
| `perception_models/yoloe/` | letterbox, TensorRT encoder and decoder, instances |
| `perception_models/dora_rgb_source.py` | frames from a rosbag, for tests |
| `dora/` | message notes and an example graph |
| `scripts/` | install, export and engine build |
| `data/` | weights and engines, made on the robot, not in git |

## Install and engines

`hound_core/scripts/build_hound_stack.sh` does both steps. By hand:

```bash
bash scripts/install_deps.sh
bash scripts/build_yoloe_soft_engines.sh yoloe-26l-seg.pt     # 3 cameras, 64 prompts
```

An engine runs only on the Jetson that built it. Never copy one.

Do not use the Orin's DLA (`USE_DLA=1`). Measured in December 2026: it gives the planner no more GPU time than INT8 on the GPU, and transformer models get much slower.

## Tests

```bash
python3 -m pytest test
python3 self_test/mask_bits_check.py        # needs the GPU
```

The older CLIPSeg, NanoSAM and YOLO-World code is in the history before 2026-12-31 and on the older branches.
