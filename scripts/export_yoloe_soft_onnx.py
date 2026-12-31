#!/usr/bin/env python3
"""Export the YOLOE head decoder in "soft map" form: k prompts in ONE pass -> one soft map per prompt.

  decoder  p3, p4, p5, pe [1,k,512] -> soft [B,k,H/4,W/4] (fp32), conf [B,k]

Per prompt: top-1 anchor of the dense one2one class score (conf), that anchor's box and mask coefficients,
soft = sigmoid(coef @ proto) * conf, zero outside the box. The text only enters in the class-score einsum, so
the prompts do not compete (no NMS / top-k across classes). Differs from rlg26n probes (max over ALL instances).
Also exports the encoder at the same static batch (needed for batch 3).

  python3 scripts/export_yoloe_soft_onnx.py --weights .../yoloe-26n-seg.pt --stem yoloe26n_soft_b3 --batch 3 --data-dir data/bench26n
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn

from export_yoloe_onnx import FP32_OPS, PROMPTS
from perception_models.yoloe.shared import load_yoloe, make_predictor


class SoftDecoder(nn.Module):
    def __init__(self, head, topn=1, instances=False):
        super().__init__()
        self.h = head
        self.instances = instances  # also return the per-anchor boxes / scores / coefficients and the prototypes (instance masks are assembled downstream)
        self.topn = topn  # anchors per prompt; their masks are combined by per-pixel max (topn=1: single best anchor)

    def forward(self, p3, p4, p5, pe):
        h = self.h
        b, k = p3.shape[0], pe.shape[1]
        feats = [p3, p4, p5, pe.expand(b, -1, -1)]
        d = h.forward_head(feats, **h.one2one)  # boxes, scores (logits), mask_coefficient, feats
        y = h._inference(d)  # [B, 4+k+32, A]: xyxy boxes (input px), sigmoid scores, coefs
        proto = h.proto(feats, return_semantic=False)  # [B,32,H/4,W/4]
        boxes, scores, coef = y[:, :4], y[:, 4 : 4 + k], y[:, 4 + k :]
        n = self.topn
        conf, idx = scores.topk(n, dim=2)  # [B,k,n]
        idx = idx.reshape(b, k * n, 1)
        gb = boxes.transpose(1, 2).gather(1, idx.expand(-1, -1, 4))  # [B,k*n,4]
        gc = coef.transpose(1, 2).gather(1, idx.expand(-1, -1, coef.shape[1]))  # [B,k*n,32]
        ph, pw = proto.shape[2:]
        sy, sx = p3.shape[2] * 8 / ph, p3.shape[3] * 8 / pw  # input px per proto px
        xs = (torch.arange(pw, device=p3.device, dtype=gb.dtype) + 0.5) * sx
        ys = (torch.arange(ph, device=p3.device, dtype=gb.dtype) + 0.5) * sy
        inx = (xs[None, None] >= gb[..., 0:1]) & (xs[None, None] < gb[..., 2:3])  # [B,k*n,W]
        iny = (ys[None, None] >= gb[..., 1:2]) & (ys[None, None] < gb[..., 3:4])  # [B,k*n,H]
        logit = torch.einsum("bkc,bchw->bkhw", gc, proto)
        soft = logit.sigmoid() * conf.reshape(b, k * n)[..., None, None] * (iny[..., :, None] & inx[..., None, :])
        soft = soft.reshape(b, k, n, ph, pw).amax(2)
        if self.instances:
            return soft, conf[..., 0], gb.reshape(b, k, n, 4), conf, gc.reshape(b, k, n, -1), proto
        conf = conf[..., 0]  # best anchor's score per prompt
        return soft, conf


def to_fp16_keep_tail(src: Path, dst: Path, extra=()):
    """fp16 body like export_yoloe_onnx.to_fp16_body, but every node at or after the mask Einsum stays fp32 (mixed Mul inputs otherwise)."""
    import onnx
    from onnxconverter_common import float16

    float16.remove_unnecessary_cast_node = lambda graph: None
    model = onnx.load(str(src))
    tail, seen = [], {"/Einsum_output_0"}
    for n in model.graph.node:  # nodes are topologically sorted
        if n.op_type == "Einsum" or any(i in seen for i in n.input):
            seen.update(n.output)
            tail.append(n.name)
    model = float16.convert_float_to_float16(model, keep_io_types=True, node_block_list=tail,
                                             op_block_list=FP32_OPS + list(extra) + float16.DEFAULT_OP_BLOCK_LIST)
    onnx.save(model, str(dst))
    print("fp32 tail nodes:", len(tail))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--topn", type=int, default=1)
    ap.add_argument("--instances", action="store_true", help="decoder also outputs boxes [B,k,n,4], scores [B,k,n], coefs [B,k,n,32], proto [B,32,H/4,W/4]")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--extra-fp32-ops", default="Concat,Gather")
    a = ap.parse_args()

    m, enc, dec, pe = load_yoloe(a.weights, PROMPTS)
    make_predictor(m, 0.05, 0.7)
    head = dec.head
    a.data_dir.mkdir(parents=True, exist_ok=True)
    img = torch.rand(a.batch, 3, a.height, a.width, device="cuda")
    with torch.inference_mode():
        feats = tuple(f.clone() for f in enc(img))
    pe = pe.clone()

    enc_path = a.data_dir / f"{a.stem}_encoder.onnx"
    torch.onnx.export(enc, (img,), str(enc_path), opset_version=a.opset, dynamo=False, input_names=["image"], output_names=["p3", "p4", "p5"])
    print("wrote", enc_path)

    wrap = SoftDecoder(head, a.topn, a.instances).eval()
    with torch.inference_mode():  # sanity: shapes
        outs = wrap(*feats, pe)
    print("outputs", [tuple(o.shape) for o in outs])
    dec_path = a.data_dir / f"{a.stem}_decoder.onnx"
    torch.onnx.export(
        wrap, (*feats, pe), str(dec_path), opset_version=a.opset, dynamo=False,
        input_names=["p3", "p4", "p5", "pe"], output_names=["soft", "conf", "inst_box", "inst_score", "inst_coef", "proto"][: len(outs)], dynamic_axes={"pe": {1: "n"}},
    )
    print("wrote", dec_path)
    to_fp16_keep_tail(dec_path, dec_path.with_suffix(".fp16.onnx"), [o for o in a.extra_fp32_ops.split(",") if o])
    print("wrote", dec_path.with_suffix(".fp16.onnx"))


if __name__ == "__main__":
    main()
