#!/usr/bin/env python3
"""Check grid_bits (dora_yoloe mask_bits) against perception_models.yoloe.instances.instances(), the numpy instance-mask
reference on the prototype grid. Random coefficients, prototypes and boxes; several instances per prompt; prompts 0..63
(bit 63 included). Checks grid_instances (instance word: 4 slots, best first) against a per-pixel loop.
Also checks the dora_io round trip of a uint64 array. Needs torch (CUDA if available).
Run:  python3 self_test/mask_bits_check.py   (PYTHONPATH = repo root). Prints MASK_BITS_CHECK_OK or exits 1."""
import sys

import numpy as np
import torch

from perception_models.dora_io import decode, encode_mask_bits
from perception_models.dora_yoloe import INST_SLOTS, STRIDE, _grid_masks, grid_bits, grid_instances
from perception_models.yoloe.instances import instances

dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(0)
fails = 0
for trial in range(20):
    k, n, ph, pw = 64, 8, 96, 160
    proto = rng.normal(size=(32, ph, pw)).astype(np.float32)
    coef = rng.normal(size=(k, n, 32)).astype(np.float32) * 0.3
    x1 = rng.uniform(0, pw * STRIDE * 0.8, size=(k, n)); y1 = rng.uniform(0, ph * STRIDE * 0.8, size=(k, n))
    box = np.stack([x1, y1, x1 + rng.uniform(8, 300, size=(k, n)), y1 + rng.uniform(8, 200, size=(k, n))], -1).astype(np.float32)
    prompts = rng.choice(k, size=12, replace=False).tolist() + [63, 0]
    keep = [(int(p), int(i)) for p in prompts for i in rng.choice(n, size=rng.integers(1, 4), replace=False)]
    crop = (int(rng.integers(0, 4)), ph - int(rng.integers(0, 4)), int(rng.integers(0, 4)), pw - int(rng.integers(0, 4)))
    got = grid_bits(keep, torch.from_numpy(box).to(dev), torch.from_numpy(coef).to(dev), torch.from_numpy(proto).to(dev), crop)
    got = got.cpu().numpy().view(np.uint64)
    want = np.zeros((ph, pw), np.uint64)
    for p, i in keep:  # instances() with a threshold below every score keeps exactly this anchor
        m = instances(box[p, i:i + 1], np.ones(1), coef[p, i:i + 1], proto, conf_thr=0.5, iou_thr=1.0, stride=STRIDE)[0]["mask"]
        want[m] |= np.uint64(1) << np.uint64(p)
    want = want[crop[0]:crop[1], crop[2]:crop[3]]
    diff = int((got != want).sum())
    if diff:
        # float32 einsum on GPU vs numpy tensordot: allow cells with |logit| tiny
        print(f"trial {trial}: {diff} cells differ of {want.size}")
        if diff > 0.001 * want.size:
            fails += 1
    if trial == 0:
        print(f"trial 0: {len(keep)} instances, bit 63 cells {int(((got >> np.uint64(63)) & np.uint64(1)).sum())}, "
              f"set cells {int((got != 0).sum())}/{got.size}")

# instance word: up to 4 covering instances per pixel, in the given (score) order, slot = (prompt << 10) | id
for trial in range(10):
    k, n, ph, pw = 64, 8, 48, 80
    proto = rng.normal(size=(32, ph, pw)).astype(np.float32)
    coef = rng.normal(size=(k, n, 32)).astype(np.float32) * 0.3 + 0.2  # biased positive: many overlaps
    x1 = rng.uniform(0, pw * STRIDE * 0.5, size=(k, n)); y1 = rng.uniform(0, ph * STRIDE * 0.5, size=(k, n))
    box = np.stack([x1, y1, x1 + rng.uniform(40, 300, size=(k, n)), y1 + rng.uniform(40, 200, size=(k, n))], -1).astype(np.float32)
    keep = [(int(p), int(i)) for p in (0, 63, 5, 17) for i in range(int(rng.integers(1, 5)))]
    crop = (1, ph - 2, 2, pw - 1)
    gm = _grid_masks(keep, torch.from_numpy(box).to(dev), torch.from_numpy(coef).to(dev), torch.from_numpy(proto).to(dev))
    ip = np.array([p for p, _ in keep], np.int32)
    got = grid_instances(gm, ip, crop)
    mm = gm.cpu().numpy()[:, crop[0]:crop[1], crop[2]:crop[3]]
    want = np.zeros(mm.shape[1:], np.uint64)
    for y in range(mm.shape[1]):
        for x in range(mm.shape[2]):
            cover = np.flatnonzero(mm[:, y, x])[:INST_SLOTS]
            for s_, j in enumerate(cover):
                want[y, x] |= np.uint64((int(ip[j]) << 10) | (j + 1)) << np.uint64(16 * s_)
    if (got != want).any() or got.dtype != np.uint64:
        print(f"FAIL: instance word trial {trial}: {int((got != want).sum())} cells differ")
        fails += 1
    if trial == 0:
        full = int(((got >> np.uint64(48)) != 0).sum())
        print(f"instance word trial 0: {len(keep)} instances, cells with 4 slots used {full}, any {int((got != 0).sum())}/{got.size}")

msg = encode_mask_bits(stamp=1.5, channels=[f"p{c}" for c in range(64)], prompt_version=3,
                       cameras=[{"name": "camera_front", "stamp": 1.5, "height": 2, "width": 2,
                                 "bits": np.array([[0, 1], [2 ** 63, 2 ** 64 - 1]], np.uint64), "K": np.eye(3)}])
t, b = decode(msg)
rt = b["cameras"][0]["bits"]
msg2 = encode_mask_bits(stamp=1.5, channels=["a"], prompt_version=3,
                        cameras=[{"name": "c", "stamp": 1.5, "height": 1, "width": 2, "bits": np.zeros((1, 2), np.uint64),
                                  "inst": np.array([[(63 << 58) | (1023 << 48), 1]], np.uint64),
                                  "instances": {"id": np.array([1], np.int32), "prompt_idx": np.array([63], np.int32),
                                                "score": np.array([0.5], np.float32), "box": np.zeros((1, 4), np.float32)}}])
c2 = decode(msg2)[1]["cameras"][0]
if c2["inst"][0, 0] != np.uint64((63 << 58) | (1023 << 48)) or list(c2["instances"]["prompt_idx"]) != [63]:
    print("FAIL: dora_io round trip of the instance word", c2["inst"], c2["instances"])
    fails += 1
if t != "mask_bits" or rt.dtype != np.uint64 or rt[1, 1] != np.uint64(2 ** 64 - 1) or rt[1, 0] != np.uint64(2 ** 63):
    print("FAIL: dora_io round trip of uint64 bits", t, rt.dtype, rt)
    fails += 1
try:
    encode_mask_bits(stamp=0.0, channels=[str(c) for c in range(65)], prompt_version=0, cameras=[])
    print("FAIL: 65 channels accepted")
    fails += 1
except ValueError:
    pass
if fails:
    sys.exit(1)
print("MASK_BITS_CHECK_OK")
