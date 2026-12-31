#!/usr/bin/env python3
"""Export YOLOE encoder and head decoder to ONNX (batch 1, static 384x640, decoder prompts N dynamic).

  encoder  image [1,3,H,W]         -> p3, p4, p5
  decoder  p3, p4, p5, pe [1,N,512] -> pred [1,*,*], proto [1,32,*,*]

Example:
  python3 scripts/export_yoloe_onnx.py --weights .../yoloe-11l-seg.pt --stem yoloe11l --data-dir data
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from perception_models.yoloe.shared import load_yoloe, make_predictor

PROMPTS = ["ground", "dirt", "grass", "tree", "wall", "pillar", "steps", "people", "aruco marker"]


class DecoderExport(nn.Module):
    """Head decoder returning plain tensors (prediction, protos)."""

    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, p3, p4, p5, pe):
        (y, proto), _ = self.dec((p3, p4, p5), pe)  # non-export head output: ((y, proto), preds)
        return y, proto


# The generic fp16 converter in trt_common.sh fails on the YOLOE contrastive head (Clip/ReduceL2 dtype mix),
# so the decoder is converted here, with these ops kept in fp32 (the converter inserts the casts).
FP32_OPS = ["ReduceL2", "Clip", "Range", "TopK", "Softmax", "Div"]


def to_fp16_body(src: Path, dst: Path, extra=()):
    import onnx
    from onnxconverter_common import float16

    float16.remove_unnecessary_cast_node = lambda graph: None  # converter bug: crashes on this graph
    model = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True, op_block_list=FP32_OPS + list(extra) + float16.DEFAULT_OP_BLOCK_LIST)
    onnx.save(model, str(dst))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--stem", required=True, help="e.g. yoloe11l")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--batch", type=int, default=1, help="static batch (3 = the three cameras)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--fixed-n", type=int, default=0, help="fixed prompt count instead of dynamic")
    ap.add_argument("--extra-fp32-ops", default="", help="comma list of more ONNX ops kept fp32 in the decoder (26n: Concat,Gather)")
    args = ap.parse_args()

    m, enc, dec, pe = load_yoloe(args.weights, PROMPTS)
    # Put the head in the state ultralytics' own predict uses BEFORE tracing. Without this the end2end (26) head
    # exports multi-label top-k (same box twice with two classes); stock predict returns one label per box.
    make_predictor(m, 0.05, 0.7)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    img = torch.rand(args.batch, 3, args.height, args.width, device="cuda")
    with torch.inference_mode():
        feats = enc(img)
    feats = tuple(f.clone() for f in feats)
    pe = pe.clone()

    enc_path = args.data_dir / f"{args.stem}_encoder_{args.height}x{args.width}.onnx"
    torch.onnx.export(
        enc, (img,), str(enc_path), opset_version=args.opset, dynamo=False,
        input_names=["image"], output_names=["p3", "p4", "p5"],
    )
    print("wrote", enc_path)

    dec_path = args.data_dir / f"{args.stem}_decoder.onnx"
    wrap = DecoderExport(dec).eval()
    dyn = None if args.fixed_n else {"pe": {1: "n"}}
    torch.onnx.export(
        wrap, (*feats, pe), str(dec_path), opset_version=args.opset, dynamo=False,
        input_names=["p3", "p4", "p5", "pe"], output_names=["pred", "proto"], dynamic_axes=dyn,
    )
    print("wrote", dec_path)
    fp16_path = dec_path.with_suffix(".fp16.onnx")
    to_fp16_body(dec_path, fp16_path, [o for o in args.extra_fp32_ops.split(",") if o])
    print("wrote", fp16_path)


if __name__ == "__main__":
    main()
