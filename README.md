# perception_models

CLIPSeg + NanoSAM + YOLO-World **backends**, Dora nodes, and ONNX/TensorRT artifacts for HOUND.

## Layout

```
perception_models/
  perception_models/
    clipseg/ nanosam_trt/ yolo_world/   # inference backends
    dora_*.py cuda_ipc.py utils.py      # Dora ROS nodes
    seg_ops.py sam_box_merge.py
  dora/                                 # dataflows + design notes
  scripts/                              # export / trtexec / install_deps / dora wrappers
  data/                                 # *.onnx / *.engine (built on device)
  legacy/                               # old ROS clipseg/sam nodes (not launched)
```

Mission bring-up still lives in `hound_core` (SSoT + launch); it starts these
Dora graphs via `dora run`.

## Install deps

```bash
bash /root/colcon_ws/src/perception_models/scripts/install_deps.sh
```

Skips mesh-ICP / FoundationStereo / spencer_port.

## Engines

Under `data/` (rebuild per Jetson — do not copy `.engine` across boxes).

One shot for 3-cam SSoT: CLIPSeg vision+FiLM **batch 3**, **9** FiLM prompts,
NanoSAM encoder **512** dynamic batch 3, decoder opt **16** / max **32**.

```bash
# Default: FP16 + Jetson DLA (allowGPUFallback for unsupported layers)
bash scripts/build_all_engines.sh

# GPU only:
USE_DLA=0 bash scripts/build_all_engines.sh
```

Writes (then point SSoT at these):

- `clipseg_vision_rd16_224_b3.engine`
- `clipseg_film_rd16_224_b3_p9.engine`
- `resnet18_image_encoder_512_dyn.engine`
- `mobile_sam_mask_decoder_batched_512.engine`

`USE_DLA=0` is the default. `USE_DLA=1` passes `--useDLACore` + `--allowGPUFallback` to `trtexec`
when TensorRT reports `num_DLA_cores > 0`. If TRT reports 0 DLA cores, builds
fall back to GPU FP16. Do not use the DLA for this pipeline: see "DLA: do not use" below. `build_all_engines.sh` maps vision/encoder → DLA 0, FiLM/decoder → DLA 1
when DLA is available. Dynamic-shape NanoSAM: `USE_DLA_DYNAMIC=0` if needed.

The NanoSAM encoder starts from `data/resnet18_image_encoder.onnx`. NVIDIA's Drive link for that file is dead. Download the copy that matches the file this tree was built from:

https://raw.githubusercontent.com/johnnynunez/nanosam/main/data/resnet18_image_encoder.onnx

```bash
wget -O data/resnet18_image_encoder.onnx \
  https://raw.githubusercontent.com/johnnynunez/nanosam/main/data/resnet18_image_encoder.onnx
```

Then `build_all_engines.sh`. It reshapes that ONNX to 512 and builds the engine. Do not copy the `.engine` onto another Jetson.

Upstream NanoSAM tooling: `nanosam-src/` (`pip install -e`).

## DLA: do not use

Measured on 2026-12-07/08. Board: Jetson AGX Orin, MAXN. Host: L4T R39.2.2. Container: TensorRT 11.4.1.

**Result.** The DLA works, but it does not free the GPU for the planner. The build scripts use `USE_DLA=0` by default. Do not set `USE_DLA=1`.

### Planner speed with perception running

The table gives expansions/s as a fraction of the planner alone. Each value is the paired mean over 170 problems, with the 95% CI.

| Perception engines | Bi-IGHA* | IGHA* |
|---|---:|---:|
| GPU FP16 (default) | 0.50 ± 0.02 | 0.53 ± 0.02 |
| GPU INT8 | 0.53 ± 0.02 | 0.57 ± 0.03 |
| INT8, NanoSAM encoder on DLA 0 | 0.54 ± 0.02 | 0.55 ± 0.02 |
| INT8, CLIPSeg vision + FiLM + encoder on DLA | 0.27 ± 0.01 | 0.30 ± 0.02 |

- The encoder on the DLA gives the same planner speed as GPU INT8.
- CLIPSeg on the DLA makes the planner and perception slower. Perception e2e goes from 52 ms to 348 ms.
- The planner alone was 5–8% faster at the end of the study than at the start. The GPU INT8 gain is inside that drift.
- YOLO-World (30 ms per frame, torch FP16) always runs on the GPU. It has no TensorRT engine.

### Why the DLA is slow

- **FP16 on this DLA is slow.** One DLA core gives about 0.8 TFLOPS in FP16 and about 20 TOPS in INT8. The FP16 NanoSAM encoder (batch 1) takes 44 ms on the DLA and 1.1 ms on the GPU. The clocks are at maximum and the firmware reports 100% busy. The cause is not clocks or memory.
- **INT8 is still slower than the GPU.** The INT8 encoder (batch 3) takes 13.3 ms on the DLA and 2.9 ms on the GPU in FP16.
- **Transformers do not fit the DLA.** CLIPSeg vision and FiLM move most layers to the GPU (594 and 200 fallback lines). Each call switches between DLA and GPU many times.
- **Dynamic shapes do not run on the DLA.** The SAM decoder has a variable box count. DLA needs min = opt = max, so the decoder stays on the GPU.

### Traps that give wrong results

- **Silent zeros.** On the legacy default CUDA stream, `execute_async_v3` returns `False` for a DLA engine. `torch2trt.TRTModule` ignores that return value, so the output stays all 0. Make the stream with `cudaStreamCreateWithFlags` (cuda-python) and wrap it in `torch.cuda.ExternalStream`.
- **The torch stream pool breaks cuDLA.** `torch.cuda.Stream()` makes a pool of more than 100 streams. After 99 CUDA streams in one process, cuDLA cannot make a device handle. Before the DLA context exists, you get `at most 16 device handles per DLA`. After it exists, you get `cudaErrorExternalDevice`. A stream from `cudaStreamCreateWithFlags` does not use the pool.
- **The runtime picks the DLA core.** An engine built with `--useDLACore=1` runs on DLA 0 unless you set `runtime.DLA_core = 1` before you deserialize it. The repo loaders do not set it.
- **`nvdla_sync_wait ... timedout` in `dmesg` is noise.** These lines also appear when the output is correct. Do not debug them.
- **`trtexec` prints `PASSED` after a failed DLA submit.** Compare the output values with a GPU engine. Use `--exportOutput`.
- **A DLA engine that returns zeros looks fast.** Check the output before you time it.
- **TensorRT 11 needs explicit INT8.** It has no calibrator. Use Q/DQ ONNX (for example `onnxruntime.quantization.quantize_static`). Use FP16 scales: with FP32 scales, the layers become FP32 and the DLA rejects them. Do not quantize biases: TensorRT rejects Int32 DQ inputs. The GPU has no INT8 kernel for the 3-channel stem conv, so keep that conv in FP16 for GPU engines.
- **The TRT 11.4.1 DLA compiler can crash.** A plain torchvision ResNet18 fails with `Assertion wrappers[index] != nullptr` (`dlaCompilerAPIWrapper.cpp:144`), then segfaults.

### Container setup for DLA (not in git)

- TensorRT 11.4.1 with `libnvinfer-dla-compiler11`.
- `libcudla-13-2`, plus `ln -sfn /usr/local/cuda-13.2/targets/sbsa-linux/lib/libcudla.so.1 /usr/lib/aarch64-linux-gnu/libcudla.so.1`. Without the link, TRT reports 0 DLA cores.
- `torch2trt/trt_module.py` ignores the return value of `execute_async_v3`. Make it raise before you test a DLA engine.

The study scripts, logs and tables are in `/root/colcon_ws/dla_study_2026_12_08/`. `analyze.py` prints the tables.
