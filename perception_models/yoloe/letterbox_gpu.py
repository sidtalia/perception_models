"""GPU letterbox for the YOLOE encoder: same geometry as shared.letterbox, but on uint8 frames already on the GPU.

  x, (scale, top, left) = letterbox_gpu(u8)     u8 [B,h,w,3] uint8 RGB (cuda)  ->  x [B,3,H,W] float 0..1 (cuda), same pad value 114 as the CPU version

Frames of the native long side (scale 1.0, e.g. 640x360) are only padded and converted, so the result equals shared.letterbox up to float rounding (about 1e-8 mean difference).
Other sizes are resized bilinearly in float and rounded to uint8 values: at most one 8-bit level (1/255) from cv2.INTER_LINEAR on the test frames (see self_test/letterbox_gpu_parity.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def letterbox_gpu(u8: torch.Tensor, long_side: int = 640, stride: int = 32, value: int = 114):
    b, h, w, _ = u8.shape
    s = long_side / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    x = u8.permute(0, 3, 1, 2).float()
    if (nh, nw) != (h, w):
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False).round_().clamp_(0, 255)
    H, W = -(-nh // stride) * stride, -(-nw // stride) * stride
    top, left = (H - nh) // 2, (W - nw) // 2
    canvas = torch.full((b, 3, H, W), float(value), device=u8.device)
    canvas[:, :, top : top + nh, left : left + nw] = x
    return canvas / 255.0, (s, top, left)
