"""YOLOE split for Dora: image encoder (backbone+neck) | text embeddings (once) | head decoder.

YOLOE text enters only at the very end of the head (per-anchor dot product with the 512-d text embedding),
so backbone+neck can run without any text. Same idea as CLIPSeg vision tower | FiLM decoder.

  encoder  image [B,3,H,W] float 0..1  ->  3 feature maps (strides 8/16/32)
  pe       get_text_pe(prompts) once   ->  [1,N,512]   (MobileCLIP + reprta; the text encoder can then be freed)
  decoder  features + pe               ->  the model's own raw head output (same as model.predict sees)
  post     ultralytics' own predictor.postprocess (NMS / end2end top-k + mask protos) -> masks per prompt
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn


class YoloeEncoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        y = []
        for m in self.net.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.net.save else None)
        head = self.net.model[-1]
        return tuple(x if j == -1 else y[j] for j in head.f)


class YoloeDecoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.head = net.model[-1]

    def forward(self, feats, pe):
        b = feats[0].shape[0]
        cls_pe = pe.to(device=feats[0].device, dtype=feats[0].dtype)
        if cls_pe.shape[0] != b:
            cls_pe = cls_pe.expand(b, -1, -1)
        return self.head(list(feats) + [cls_pe])


def load_yoloe(weights: str, prompts: list[str], device="cuda"):
    """-> (YOLOE wrapper with classes set, encoder, decoder, pe [1,N,512]). Text encoder runs here, once."""
    from ultralytics import YOLOE

    m = YOLOE(weights)
    pe = m.get_text_pe(prompts)  # MobileCLIP + reprta
    m.set_classes(prompts, pe)  # also sets head.nc = N and names
    net = m.model.eval().to(device).float()
    return m, YoloeEncoder(net).eval(), YoloeDecoder(net).eval(), pe.to(device).float()


def load_encoder(weights: str, device="cuda") -> YoloeEncoder:
    """Image encoder only: no text model is loaded (the decoder process owns the text embeddings)."""
    from ultralytics import YOLOE

    return YoloeEncoder(YOLOE(weights).model.eval().to(device).float()).eval()


def letterbox(rgb: np.ndarray, long_side: int = 640, stride: int = 32, value: int = 114):
    """RGB uint8 [h,w,3] -> (tensor [1,3,H,W] float 0..1 on CPU, (scale, pad_top, pad_left))."""
    h, w = rgb.shape[:2]
    s = long_side / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    im = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else rgb
    H, W = -(-nh // stride) * stride, -(-nw // stride) * stride
    top, left = (H - nh) // 2, (W - nw) // 2
    canvas = np.full((H, W, 3), value, np.uint8)
    canvas[top : top + nh, left : left + nw] = im
    t = torch.from_numpy(canvas).permute(2, 0, 1)[None].float() / 255.0
    return t, (s, top, left)


def make_predictor(m, conf: float, iou: float, imgsz: int = 640):
    """Build ultralytics' predictor once (so we can reuse its postprocess), without running real frames."""
    m.predict(np.zeros((64, 64, 3), np.uint8), conf=conf, iou=iou, imgsz=imgsz, half=False, verbose=False)
    return m.predictor


def postprocess_batch(predictor, preds, img_tensor, orig_bgr_list):
    """-> list of ultralytics Results, one per image of the batch.

    One image at a time: ultralytics' end2end (26) postprocess returns a result for the first image only when given a batch.
    The second element of the head output is not read by postprocess (checked), so it is dropped.
    """
    (y, proto), _ = preds
    return [
        predictor.postprocess(((y[j : j + 1], proto[j : j + 1]), None), img_tensor[j : j + 1], [bgr])[0]
        for j, bgr in enumerate(orig_bgr_list)
    ]


def postprocess(predictor, preds, img_tensor, orig_bgr):
    """-> ultralytics Results for one image (boxes / masks / cls in original image coordinates)."""
    return predictor.postprocess(preds, img_tensor, [orig_bgr])[0]
