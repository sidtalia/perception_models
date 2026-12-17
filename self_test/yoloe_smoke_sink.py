#!/usr/bin/env python3
"""Test consumer for dora_yoloe: validates every masks / soft_maps message, and changes the prompts once at run time (also tests soft_channels / instance_prompts).
Exits with an error text in its log if a check fails; prints SMOKE_OK at the end."""
import json
import os
import sys

import numpy as np
import pyarrow as pa
from dora import Node

from perception_models.dora_io import decode, encode

cfg = json.load(open(os.environ["HOUND_SEG_CONFIG"]))
node = Node()
first = list(cfg["prompts"])
new = first + ["chair"]
UPDATE_AT, N_STOP, got = 15, cfg["smoke_frames"] - 5, {"masks": 0, "soft_maps": 0}
sent, swap_seen, errs, n_masks, area_frac = False, None, [], [0], []


def check(c, msg):
    if not c:
        errs.append(msg)


for ev in node:
    if ev is None or ev.get("type") == "STOP":
        break
    if ev.get("type") != "INPUT":
        continue
    eid = ev["id"]
    typ, body = decode(ev["value"])
    got[eid] += 1
    check(typ == {"masks": "seg_masks", "soft_maps": "soft_maps"}[eid], f"{eid}: type {typ}")
    cams = body["cameras"]
    check(len(cams) == 3, f"{eid}: {len(cams)} cameras")
    ver = body["prompt_version"]
    if eid == "masks":
        for c in cams:
            m = c["masks"]
            check(m.dtype == np.uint8 and m.shape[1:] == (360, 640), f"masks {m.shape} {m.dtype}")
            check(len(c["scores"]) == len(m) == len(c["prompt_idx"]) == len(c["boxes"]), "masks: lengths differ")
            check(bool(np.all(np.diff(c["scores"]) <= 0)), "masks: not sorted by score")
            for mk, bx in zip(m, c["boxes"]):  # every mask is non-empty and lies inside its (image px) box
                ys, xs = np.nonzero(mk)
                check(len(ys) > 0, "empty mask")
                if len(ys):
                    check(xs.min() >= bx[0] - 1 and xs.max() <= bx[2] + 1 and ys.min() >= bx[1] - 1 and ys.max() <= bx[3] + 1, f"mask outside box {bx}")
                n_masks[0] += 1
                area_frac.append(len(ys) / ((bx[2] - bx[0]) * (bx[3] - bx[1]) + 1e-9))
            if ver >= 2 and swap_seen is not None:
                check(set(c["prompt_idx"].tolist()) <= {len(new) - 1}, f"after update only 'chair' may have instances, got {c['prompt_idx']}")
        n_inst = sum(len(c["scores"]) for c in cams)
    else:
        chans = body["channels"]
        for c in cams:
            m = c["maps"]
            check(m.dtype == np.float16 and m.shape == (len(chans), 90, 160), f"maps {m.shape} {m.dtype}")
            check(bool(np.isfinite(m).all()) and float(m.min()) >= 0 and float(m.max()) <= 1.0, "maps out of 0..1")
            check("K" in c and c["K"].shape == (3, 3), "no K")
            if "K" in c:
                check(abs(c["K"][0, 0] - 144.0) < 1e-6 and abs(c["K"][0, 2] - ((319.5 + 0.5) / 4 - 0.5)) < 1e-6, f"K {c['K'].tolist()}")
        if ver >= 2 and swap_seen is None:
            swap_seen = got["soft_maps"]
            print(f"prompt update v{ver} visible after {swap_seen - UPDATE_AT} more batches; channels {chans}", flush=True)
            check(chans == ["person", "chair"], f"channels {chans}")
        if ver == 1:
            check(chans == first, f"channels {chans}")
        if got["soft_maps"] == 5:
            print(f"soft_maps: channels {chans}, grid {cams[0]['maps'].shape[1:]}, K {np.round(cams[0]['K'], 3).tolist()}, max {max(float(c['maps'].max()) for c in cams):.3f}", flush=True)
    if eid == "soft_maps" and got["soft_maps"] == UPDATE_AT and not sent:
        node.send_output("prompt", encode("prompts", {"prompts": new, "soft_channels": ["person", "chair"], "instance_prompts": ["chair"]}))
        sent = True
    if eid == "masks" and got["masks"] in (5, 10):
        print(f"masks: {n_inst} instances in batch {got['masks']}", flush=True)
    if got["soft_maps"] >= N_STOP and got["masks"] >= N_STOP:
        break
check(swap_seen is not None, "prompt update never became visible")
check(n_masks[0] > 0, "no instance masks at all")
if area_frac:
    print(f"{n_masks[0]} instance masks checked; mask area / box area: min {min(area_frac):.2f} median {np.median(area_frac):.2f} max {max(area_frac):.2f}", flush=True)
print(f"received masks={got['masks']} soft_maps={got['soft_maps']}", flush=True)
if errs:
    print("SMOKE_FAIL", sorted(set(errs))[:10], flush=True)
    sys.exit(1)
print("SMOKE_OK", flush=True)
