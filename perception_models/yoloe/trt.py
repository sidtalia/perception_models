"""TensorRT YOLOE encoder / head decoder with the same call signatures as the torch modules in shared.py.

  enc = YoloeEncoderTRT(".../yoloe11l_encoder_384x640_fp16.engine")
  dec = YoloeDecoderTRT(".../yoloe11l_decoder_fp16.engine")
  feats = enc(img)               # img [1,3,384,640] float 0..1 (cuda)  -> tuple of 3 float32 tensors
  out = dec(feats, pe)           # pe [1,N,512]                          -> ((pred, proto), None)
  shared.postprocess(predictor, out, img, orig_bgr)

Engines are built by scripts/build_yoloe_soft_engines.sh. Batch is 1. Prompts N: engine profile range (1..32 by default).
"""

from __future__ import annotations

from pathlib import Path

import tensorrt as trt
import torch

_TRT2TORCH = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT32: torch.int32,
}


class _Engine:
    """Minimal TRT runner for torch CUDA tensors. Output buffers are allocated per call (callers keep them)."""

    def __init__(self, path: str):
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"YOLOE engine not found: {p}")
        logger = trt.Logger(trt.Logger.WARNING)
        with trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(p.read_bytes())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        mode = self.engine.get_tensor_mode
        self.inputs = [n for n in names if mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if mode(n) == trt.TensorIOMode.OUTPUT]

    def __call__(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        stream = torch.cuda.current_stream()
        keep = []
        for name, t in zip(self.inputs, tensors):
            t = t.to(dtype=_TRT2TORCH[self.engine.get_tensor_dtype(name)]).contiguous()
            keep.append(t)
            self.ctx.set_input_shape(name, tuple(t.shape))
            self.ctx.set_tensor_address(name, t.data_ptr())
        outs = []
        for name in self.outputs:
            shape = tuple(self.ctx.get_tensor_shape(name))
            o = torch.empty(shape, dtype=_TRT2TORCH[self.engine.get_tensor_dtype(name)], device=tensors[0].device)
            self.ctx.set_tensor_address(name, o.data_ptr())
            outs.append(o)
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        return tuple(o.float() for o in outs)  # float32 so protos and coefficients share a dtype


class YoloeEncoderTRT:
    """enc(img [1,3,H,W] float 0..1) -> tuple of 3 feature maps (float32)."""

    def __init__(self, engine_path: str):
        self.engine = _Engine(engine_path)

    @torch.inference_mode()
    def __call__(self, img: torch.Tensor):
        return self.engine(img)


class YoloeDecoderTRT:
    """dec(feats, pe [1,N,512]) -> ((pred, proto), None), the structure ultralytics' segment postprocess reads."""

    def __init__(self, engine_path: str):
        self.engine = _Engine(engine_path)

    @torch.inference_mode()
    def __call__(self, feats, pe: torch.Tensor):
        pe = pe.to(device=feats[0].device)
        pred, proto = self.engine(*feats, pe)
        return ((pred, proto), None)
