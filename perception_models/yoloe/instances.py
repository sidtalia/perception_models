"""Instance masks from the soft decoder's instance outputs (export_yoloe_soft_onnx.py --instances).
Per prompt the decoder gives its top-n anchors: box (input px, xyxy), score, 32 mask coefficients; plus the shared prototypes.
The head is trained one-anchor-per-object, but neighbouring anchors can still land on the same object, so a greedy box NMS drops the repeats."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt, rb = np.maximum(a[:2], b[:, :2]), np.minimum(a[2:], b[:, 2:])
    inter = np.clip(rb - lt, 0, None).prod(1)
    return inter / ((a[2:] - a[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(1) - inter + 1e-9)


def select(box, score, conf_thr: float = 0.25, iou_thr: float = 0.7) -> list[int]:
    """One prompt: box [n,4], score [n] -> indices of the anchors kept (score >= conf_thr, greedy box NMS), best first."""
    keep: list[int] = []
    for i in np.argsort(-score):
        if score[i] < conf_thr:
            break
        if keep and _iou(box[i], box[keep]).max() > iou_thr:
            continue
        keep.append(int(i))
    return keep


def instances(box, score, coef, proto, conf_thr: float = 0.25, iou_thr: float = 0.7, stride: int = 4):
    """One prompt: box [n,4], score [n], coef [n,32], proto [32,h,w] -> list of dicts (box, score, mask bool [h,w] on the prototype grid), best first."""
    keep = select(box, score, conf_thr, iou_thr)
    h, w = proto.shape[1:]
    ys, xs = (np.arange(h) + 0.5) * stride, (np.arange(w) + 0.5) * stride
    out = []
    for i in keep:
        x1, y1, x2, y2 = box[i]
        m = (1 / (1 + np.exp(-np.tensordot(coef[i], proto, 1)))) > 0.5
        m &= (ys[:, None] >= y1) & (ys[:, None] < y2) & (xs[None] >= x1) & (xs[None] < x2)
        out.append({"box": box[i], "score": float(score[i]), "mask": m})
    return out


def full_res_masks(coef, box, proto, hw, lb, stride: int = 4):
    """Masks at camera resolution (GPU). coef [M,32], box [M,4] (letterbox px, xyxy), proto [32,h,w], hw = (H,W) of the camera image,
    lb = (scale, top, left) from letterbox_gpu -> bool [M,H,W].
    The mask logits are upsampled (bilinear, cell centres kept), the letterbox padding is cut off, then logit > 0 (= sigmoid > 0.5) and the box crop are applied."""
    s, top, left = lb
    H, W = hw
    logit = torch.einsum("mc,chw->mhw", coef, proto)[:, None]
    logit = F.interpolate(logit, scale_factor=stride, mode="bilinear", align_corners=False)
    nh, nw = int(round(H * s)), int(round(W * s))
    logit = logit[:, :, top : top + nh, left : left + nw]
    if (nh, nw) != (H, W):
        logit = F.interpolate(logit, size=(H, W), mode="bilinear", align_corners=False)
    b = (box - box.new_tensor([left, top, left, top])) / s  # image px
    ys = torch.arange(H, device=box.device, dtype=box.dtype) + 0.5
    xs = torch.arange(W, device=box.device, dtype=box.dtype) + 0.5
    inside = (ys[None, :, None] >= b[:, 1, None, None]) & (ys[None, :, None] < b[:, 3, None, None]) \
        & (xs[None, None, :] >= b[:, 0, None, None]) & (xs[None, None, :] < b[:, 2, None, None])
    return (logit[:, 0] > 0) & inside
