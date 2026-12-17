#!/usr/bin/env python3
"""Geometry checks for the dora_yoloe node. No engines and no bag: needs torch + CUDA only.

  1. grid_intrinsics: render a blob at the pixel a 3D point projects to, letterbox it with letterbox_gpu, average-pool 4x4 (the decoder grid),
     crop like the node does, and compare the blob centroid with the projection of the same point through the soft-map K. Error in grid cells.
  2. full_res_masks: a plane of mask logits on the prototype grid has an exact full-resolution answer (the zero line of the plane, mapped to image
     pixels), with and without a box crop. Report the fraction of pixels that differ.
Run:  python3 self_test/dora_yoloe_geometry.py   (PYTHONPATH = repo root)
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from perception_models.dora_yoloe import STRIDE, grid_intrinsics
from perception_models.yoloe.instances import full_res_masks
from perception_models.yoloe.letterbox_gpu import letterbox_gpu

SIZES = [(360, 640), (720, 1280), (480, 848)]  # native, scale 0.5, odd size (top pad not a multiple of 4)
ok = True


def camera_K(h, w):
    return np.array([[0.9 * w, 0, w / 2 - 0.5 + 7], [0, 0.9 * w, h / 2 - 0.5 - 5], [0, 0, 1.0]])


def crop_of(h, w, lb):
    s, top, left = lb
    nh, nw = int(round(h * s)), int(round(w * s))
    return top // STRIDE, -(-(top + nh) // STRIDE), left // STRIDE, -(-(left + nw) // STRIDE)


print("1. soft-map intrinsics (blob centroid vs projection through K_grid), error in grid cells")
rng = np.random.default_rng(0)
for h, w in SIZES:
    K = camera_K(h, w)
    err = []
    for _ in range(8):
        z = rng.uniform(2, 6)
        u, v = rng.uniform(0.15 * w, 0.85 * w), rng.uniform(0.2 * h, 0.8 * h)
        P = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
        yy, xx = np.mgrid[0:h, 0:w]
        img = (255 * np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * (3.0 * w / 640) ** 2))).astype(np.uint8)
        x, lb = letterbox_gpu(torch.from_numpy(np.repeat(img[None, :, :, None], 3, 3)).cuda())
        r0, r1, c0, c1 = crop_of(h, w, lb)
        g = F.avg_pool2d(x[:, :1], STRIDE)[0, 0, r0:r1, c0:c1].cpu().numpy()
        Kg = grid_intrinsics(K, lb, (r0, c0))
        eu, ev = Kg[0, 0] * P[0] / P[2] + Kg[0, 2], Kg[1, 1] * P[1] / P[2] + Kg[1, 2]
        iu, iv = int(round(eu)), int(round(ev))
        win = np.zeros_like(g); win[max(iv - 6, 0) : iv + 7, max(iu - 6, 0) : iu + 7] = 1
        wgt = g * win
        gy, gx = np.mgrid[0 : g.shape[0], 0 : g.shape[1]]
        cu, cv = (wgt * gx).sum() / wgt.sum(), (wgt * gy).sum() / wgt.sum()
        err.append(np.hypot(cu - eu, cv - ev))
    good = max(err) < 0.1
    ok &= good
    print(f"   {h}x{w} grid {r1 - r0}x{c1 - c0}: max {max(err):.3f} mean {np.mean(err):.3f}  {'OK' if good else 'FAIL'}")

print("2. full-resolution masks vs the plane's exact zero line (fraction of pixels that differ, 3 px border skipped)")
for h, w in SIZES:
    x0, lb = letterbox_gpu(torch.zeros(1, h, w, 3, dtype=torch.uint8, device="cuda"))
    s, top, left = lb
    ph, pw = x0.shape[2] // STRIDE, x0.shape[3] // STRIDE
    gy, gx = torch.meshgrid(torch.arange(ph, dtype=torch.float32), torch.arange(pw, dtype=torch.float32), indexing="ij")
    plane = ((gx - pw * 0.4) * 0.7 + (gy - ph * 0.5) * 0.4).cuda()
    proto = torch.zeros(32, ph, pw, device="cuda"); proto[0] = plane
    coef = torch.zeros(2, 32, device="cuda"); coef[:, 0] = 1.0
    full = torch.tensor([0, 0, x0.shape[3], x0.shape[2]], dtype=torch.float32, device="cuda")
    img_box = torch.tensor([0.1 * w, 0.2 * h, 0.7 * w, 0.8 * h], device="cuda")
    lb_box = img_box * s + torch.tensor([left, top, left, top], device="cuda")
    m = full_res_masks(coef, torch.stack([full, lb_box]), proto, (h, w), lb, STRIDE).cpu().numpy()
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    gxe, gye = (s * uu + (s - 1) / 2 + left - 1.5) / STRIDE, (s * vv + (s - 1) / 2 + top - 1.5) / STRIDE
    exp0 = ((gxe - pw * 0.4) * 0.7 + (gye - ph * 0.5) * 0.4) > 0
    inb = (uu + 0.5 >= img_box[0].item()) & (uu + 0.5 < img_box[2].item()) & (vv + 0.5 >= img_box[1].item()) & (vv + 0.5 < img_box[3].item())
    band = np.zeros((h, w), bool); band[3:-3, 3:-3] = True
    d = [(m[i] != e)[band].mean() for i, e in enumerate((exp0, exp0 & inb))]
    good = max(d) < 0.002 and 0.05 < exp0.mean() < 0.95
    ok &= good
    print(f"   {h}x{w}: full-frame box {d[0]:.5f}, cropped box {d[1]:.5f}  (mask covers {exp0.mean():.2f} of the frame)  {'OK' if good else 'FAIL'}")

print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
