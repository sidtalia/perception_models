#!/usr/bin/env python3
"""Timing consumer: collects the per-batch timings the node puts in the masks metadata, writes summary.json (mean / p50 / p95 / max after warmup)."""
import json
import os

import numpy as np
from dora import Node

cfg = json.load(open(os.environ["HOUND_SEG_CONFIG"]))
keys = ("node_ms", "encoder_decoder_ms", "d2h_ms", "instance_ms", "encode_ms", "n_instances")
rows = []
for ev in Node():
    if ev is None or ev.get("type") == "STOP":
        break
    if ev.get("type") == "INPUT" and ev["id"] in ("masks", "mask_bits"):  # the first output of the run (same metadata)
        m = ev["metadata"]
        rows.append([float(m[k]) for k in keys])
a = np.array(rows[cfg["sink_warmup"]:])
out = {"batches": len(rows), "after_warmup": len(a)}
for i, k in enumerate(keys):
    out[k] = dict(mean=a[:, i].mean(), p50=np.percentile(a[:, i], 50), p95=np.percentile(a[:, i], 95), max=a[:, i].max())
json.dump(out, open(os.path.join(cfg["out_dir"], "summary.json"), "w"), indent=1)
print(json.dumps(out), flush=True)
