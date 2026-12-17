#!/usr/bin/env python3
"""Test source: sends 3 still images as camera_frame messages every tick (leader camera last, so every batch is fresh). Intrinsics are synthetic."""
import glob
import json
import os
import time

import cv2
import numpy as np
from dora import Node

from perception_models.dora_io import encode

cfg = json.load(open(os.environ["HOUND_SEG_CONFIG"]))
files = sorted(glob.glob(cfg["smoke_images"]))
names = ["front", "left", "right"]
imgs = [cv2.imread(files[i * (len(files) // 3)])[:, :, ::-1] for i in range(3)]
imgs = [np.ascontiguousarray(cv2.resize(i, (640, 360))) for i in imgs]
K = np.array([[576.0, 0, 319.5], [0, 576.0, 179.5], [0, 0, 1.0]])
node, n = Node(), 0
for ev in node:
    if ev is None or ev.get("type") == "STOP":
        break
    if ev.get("type") != "INPUT":
        continue
    t = time.time()
    for name in ("left", "right", "front"):
        node.send_output(f"image_{name}", encode("camera_frame", {"name": name, "rgb": imgs[names.index(name)], "stamp": t, "intrinsics": K}))
    n += 1
    if n >= cfg["smoke_frames"]:
        break
