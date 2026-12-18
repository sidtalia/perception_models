# DLA handover

Date: 2026-12-07. Board: Jetson AGX Orin. Container: `mushr_jazzy`.
The repo on the host is `/home/hound/colcon_ws`. The container sees it at `/root/colcon_ws`.

DLA means the Deep Learning Accelerator. It is a second compute unit on the Orin. It is not the GPU.

## Result

TensorRT 11.4.1 reports 2 DLA cores. Engine builds with DLA enabled complete. A DLA engine does not run.

`enqueueV3` fails with `Failed to submit program to DLA engine` (`cudlaUtils.cpp:158`). The kernel log shows `nvdla_sync_wait` timeouts on `15880000.nvdla0` and `158c0000.nvdla1`. A later line says `nvdla0: failed to get free Queue`. The output tensor is finite and every value is 0.

`trtexec --loadEngine` on the static ResNet engine prints the same submit error, then prints `PASSED`. A `PASSED` line does not mean the DLA ran. The latency in that run (about 44 ms) is the failed wait.

The same ONNX, built with `USE_DLA=0`, returns real values. CLIPSeg vision `absmax` was 88.6. The ResNet encoder `absmax` was 0.52.

The engines in `perception_models/data/` now are that GPU rebuild. TensorRT 11 cannot load the old TensorRT 10 engines. Do not put a DLA engine back on the SSoT path until a load returns non-zero values.

## Software state

| Item | Value |
|---|---|
| Host L4T | R39 revision 2.2 (JetPack 7.2.2). Kernel `6.8.12-1029-tegra`. |
| Container TensorRT | 11.4.1.31+cuda13.4 (`libnvinfer11`). `trtexec` is `/usr/bin/trtexec`. |
| Host TensorRT apt | Still 10.16.2.10. The host copy reports 0 DLA cores. Ignore it. |
| DLA device nodes | `/dev/nvhost-ctrl-nvdla0` and `nvdla1` on the host and in the container. No `/dev/nvhost-nvdla*` channel node exists on either. |
| `libcudla` | TensorRT 11 loads `libcudla.so.1`. The package `libcudla-13-2` (13.2.86) installs it only under `/usr/local/cuda-13.2/targets/sbsa-linux/lib/`. `ld.so` does not search that directory. |

Before the symlink below, TensorRT reported 0 DLA cores after the JetPack reboot.

```bash
ln -sfn /usr/local/cuda-13.2/targets/sbsa-linux/lib/libcudla.so.1 \
  /usr/lib/aarch64-linux-gnu/libcudla.so.1
```

That link lives in the container overlay. A new container does not have it. The host library is `/usr/local/cuda/lib64/libcudla.so.1.0.0` (13.2.75, 2026-03-17, 109688 bytes). The container file is the same size and dated 2026-05-08. Nobody swapped them. A mismatch is possible and not proven.

## What compiled onto DLA

`scripts/build_all_engines.sh` assigns cores like this:

- CLIPSeg vision and the NanoSAM encoder use DLA 0.
- CLIPSeg FiLM and the NanoSAM decoder use DLA 1.

TensorRT 11 removed `--fp16`. The network is strongly typed. DLA needs FP16 weights. `scripts/trt_common.sh` writes a `.fp16.onnx` with `onnxconverter-common`, then keeps the original input and output names. The runtime still feeds float32. The container has `onnxconverter-common`. The repo does not pin it.

| Engine | DLA build result |
|---|---|
| CLIPSeg vision, batch 3 | Build passed. 22 subgraphs moved to the GPU (the transformer blocks). |
| CLIPSeg FiLM, batch 3, 9 prompts | Build passed. 10 subgraphs moved to the GPU. An earlier probe moved all 12 foreign nodes to the GPU. |
| ResNet18 encoder, static 512 | Build passed. Log has zero `falling back to GPU` lines. |
| ResNet18 encoder, batch min 1 / opt 3 / max 3 | TensorRT log: `All dla layers are falling back to GPU`. DLA requires min, opt, and max to be equal. |
| ResNet18 encoder, min = opt = max = 3 | Build passed with zero fallback lines. This is the engine whose runtime output was all zeros. |
| MobileSAM decoder, batch 1..32 | Same `All dla layers are falling back to GPU` line. Box count changes, so one fixed shape is wrong. |

`USE_DLA=1` now builds the encoder with min = opt = max = the camera batch (3). `NanoSamEncoder.warmup` uses that fixed batch. A fixed batch-3 engine rejects N=1.

## Timing

Bag: `/root/colcon_ws/bags_old/hound_2026_08_30-17_13_10`. About 1660 frames. Wall clock about 200 s. The timed engines were the GPU rebuild, not the zero-output DLA engines.

This run started CLIPSeg and YOLO-World together (`mapping:=false`). The earlier numbers ran the two graphs separately. Do not read a small delta as a DLA win or loss.

| Stage | Earlier median (ms), TensorRT 10, graphs separate | This median (ms), TensorRT 11 GPU, graphs together |
|---|---:|---:|
| `clipseg_encode` | 6.5 | 8.5 |
| `film_sam_encode` | 34.9 | 30.5 |
| `sam_decode` | 9.4 | 10.0 |
| `sam_decode_trt` | 5.6 | 6.3 |
| `e2e` | 60.8 | 60.5 |
| `yolo_detect` | 36.2 | 32.7 |

YOLO-World has no TensorRT engine. ONNX export stops on `adaptive_max_pool2d`. It stays torch FP16. `SKIP_YOLO=1` skips it during engine builds.

SSoT `segmentation.profile`, `segmentation.e2e_log`, and `yolo_world.profile` are false again. To record another run, set those flags and `timing_log` under `segmentation` and `yolo_world`. The stage names above are the log keys. `append_timing` in `perception_models/utils.py` writes `stage ms` lines.

```bash
ros2 launch hound_core hound_seg_mapping.launch.py mapping:=false \
  bag:=/root/colcon_ws/bags_old/hound_2026_08_30-17_13_10
```

Source `/root/colcon_ws/src/hound_core/config/bashrc_common` in a non-interactive `docker exec`. `mapping:=false` starts CLIPSeg, NanoSAM, and YOLO-World. It does not start mapping.

## Repo edits for this work

- `scripts/trt_common.sh` converts ONNX to FP16 and keeps the IO names.
  It also retargets a float Cast that feeds a half Conv or Mul.
  If the DLA build fails, the script builds the same ONNX on the GPU.
- The `build_clipseg_*.sh` and `build_nanosam_*.sh` scripts call `run_trtexec`. They no longer pass `--fp16`.
- `scripts/build_all_engines.sh` pins the encoder batch when `USE_DLA=1`.
- `perception_models/nanosam_trt/refiner.py` warms up at the engine batch.
- Timing hooks: `utils.append_timing`, SSoT `profile` on the CLIPSeg encoder, and `scripts/dora_yolo_world` loads the source tree.

`hound_core` also passes `timing_log` into the Dora JSON. That change is outside this folder.

## Container-only edits

These are not in git. A new container needs them again.

- TensorRT 11.4.1 packages, including `libnvinfer-dla-compiler11`.
- `libcudla-13-2` plus the `libcudla.so.1` symlink above.
- `onnxconverter-common` from pip.
- `torch2trt` does not import on TensorRT 11. `CalibrationAlgoType` and `IInt8Calibrator` are gone. `/usr/local/lib/python3.12/dist-packages/torch2trt/dataset_calibrator.py` has a stub for both. The TensorRT 10+ path in `trt_module.py` then loads engines.

## Do not

- Install `nvidia-l4t-core` inside the container. The host NVIDIA libraries are bind-mounted. The unpack fails with `Invalid cross-device link`.
- Copy over `/usr/lib/aarch64-linux-gnu/nvidia/*` from inside the container. The kernel maps those files. The move fails with `Device or resource busy`.
- Run `apt dist-upgrade` on the host. Hundreds of unrelated packages change.
- Upgrade NumPy to 2.x. This image built `cv_bridge` for NumPy 1.26. Keep `pyarrow` at 19.0.1 for the same reason.
- Time a DLA engine that returns zeros. The failure is fast and looks like a speedup.
