#!/usr/bin/env python3
"""YOLOE-26 open-vocabulary node (dora only, no ROS): camera frames -> soft maps + instance masks.

One process runs the whole chain on the GPU: letterbox -> TensorRT encoder -> TensorRT soft decoder
(top-n anchors per prompt, see ``scripts/export_yoloe_soft_onnx.py``) -> outputs.

Inputs:

* camera inputs listed in ``camera_inputs`` (default: every input whose id starts with ``image`` or
  ``cam_``): self-describing ``camera_frame`` messages. Latest-frame sync: the node runs when the
  leader (first camera) delivers a frame and every camera has one. The engines have a fixed batch
  (``yoloe_batch_n``, default 3), so the number of cameras must match.
* ``rgb``: packed multi-camera batch from ``dora_rgb_source`` (bags, isolation). No intrinsics, so
  the soft maps then carry no ``K``.
* ``prompt``: prompt update, applied at run time without a restart (see :class:`PromptBank`). A plain
  string array, or a message body ``{"prompts": [...], "soft_channels": [...], "instance_prompts": [...]}``.
  The two optional lists name subsets of ``prompts``: the prompts that get a soft-map channel, and the
  prompts that get instance masks. Default for both: all prompts.

Outputs:

* ``masks``: ``seg_masks`` message (``dora_io.encode_seg_masks``), instance masks at the camera
  resolution. The mask logits are upsampled, then thresholded, so edges stay smooth.
* ``soft_maps``: ``soft_maps`` message (``dora_io.encode_soft_maps``), float16 ``[C,H,W]`` per camera at
  the decoder grid (stride 4, letterbox padding cut off), each camera with its own grid intrinsics ``K``.

Config keys: ``prompts, soft_k, yoloe_weights, yoloe_soft_decoder, yoloe_trt_encoder, yoloe_batch_n,
camera_inputs, soft_channels, instance_prompts, inst_conf, inst_iou``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

import numpy as np
import torch

from dora import Node

from perception_models.clipseg.shared import load_seg_config
from perception_models.dora_io import (
    LatestFrameSync,
    WireError,
    decode,
    decode_camera_frame,
    encode_seg_masks,
    encode_soft_maps,
    is_camera_input,
    is_message,
    join_stamp,
    parse_prompts,
)
from perception_models.multicam_rgb_batch import unpack_rgb_batch
from perception_models.prompt_bank import PromptBank, PromptSet
from perception_models.yoloe.instances import full_res_masks, select
from perception_models.yoloe.letterbox_gpu import letterbox_gpu
from perception_models.yoloe.trt import YoloeEncoderTRT, _Engine

STRIDE = 4  # decoder grid cell = 4 letterbox pixels


def grid_intrinsics(K: np.ndarray, lb: tuple[float, int, int], crop: tuple[int, int]) -> np.ndarray:
    """Pinhole K of the cropped decoder grid. ``lb`` = (scale, top, left) of the letterbox, ``crop`` = (row0, col0) of the grid crop.

    Pixel centres sit on integer coordinates. Image pixel u -> letterbox index s*u + (s-1)/2 + left -> grid index (that - 1.5)/4 - col0.
    """
    s, top, left = lb
    r0, c0 = crop
    g = np.zeros((3, 3))
    g[0, 0], g[1, 1] = s * K[0, 0] / STRIDE, s * K[1, 1] / STRIDE
    g[0, 2] = (s * K[0, 2] + (s - 1) / 2 + left + 0.5) / STRIDE - 0.5 - c0
    g[1, 2] = (s * K[1, 2] + (s - 1) / 2 + top + 0.5) / STRIDE - 0.5 - r0
    g[2, 2] = 1.0
    return g


def _log(msg: str) -> None:
    print(f"[dora_yoloe] {msg}", flush=True)


class YoloeNode:
    def __init__(self, cfg: dict):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; the YOLOE node needs a GPU")
        self.cfg = cfg
        self.k = int(cfg["soft_k"])
        self.batch_n = int(cfg.get("yoloe_batch_n", 3))
        self.conf, self.iou = float(cfg.get("inst_conf", 0.25)), float(cfg.get("inst_iou", 0.7))
        self.camera_inputs = [str(c) for c in (cfg.get("camera_inputs") or []) if str(c)]
        self._sync = LatestFrameSync(self.camera_inputs) if self.camera_inputs else None

        from ultralytics import YOLOE

        self._text = YOLOE(str(cfg["yoloe_weights"]))
        self._stream = torch.cuda.Stream()
        self.dec = _Engine(str(cfg["yoloe_soft_decoder"]))
        self.enc = YoloeEncoderTRT(str(cfg["yoloe_trt_encoder"]))

        self._sel: dict[tuple[str, ...], tuple[list[str] | None, list[str] | None]] = {}
        self.bank = PromptBank(
            self._embed,
            max_prompts=self.k,
            on_update=lambda s: _log(f"prompts v{s.version} active: {list(s.prompts)}"),
            on_error=lambda ps, e: _log(f"WARN prompt embedding failed for {list(ps)}: {e}"),
        )
        start = parse_prompts(list(cfg["prompts"]))
        self._select(start, cfg.get("soft_channels"), cfg.get("instance_prompts"))
        self.bank.set_blocking(start)
        self.dora = Node()
        self._warned_k = False
        _log(f"up: k={self.k} batch_n={self.batch_n} cameras={self.camera_inputs or 'auto (image*/cam_*)'}")

    # -------------------------------------------------------------- prompts
    def _embed(self, prompts) -> torch.Tensor:
        """Text embeddings padded to the engine's k slots (pad slots are never read)."""
        with torch.inference_mode(), torch.cuda.stream(self._stream):
            pe = self._text.get_text_pe(list(prompts)).float()  # [1,N,512]
            out = torch.zeros(1, self.k, pe.shape[-1], device="cuda")
            out[:, : pe.shape[1]] = pe.to("cuda")
        self._stream.synchronize()
        return out

    def _select(self, prompts, soft, inst) -> None:
        """Remember which prompts get a soft channel / instance masks for this exact prompt list (looked up by the active snapshot)."""
        names = set(prompts)
        keep = {}
        for label, lst in (("soft_channels", soft), ("instance_prompts", inst)):
            if lst is None:
                keep[label] = None
                continue
            lst = [str(p) for p in lst]
            bad = [p for p in lst if p not in names]
            if bad:
                _log(f"WARN {label} not in prompts, ignored: {bad}")
            keep[label] = [p for p in lst if p in names]
        self._sel[tuple(prompts)] = (keep["soft_channels"], keep["instance_prompts"])
        for key in list(self._sel)[:-4]:  # keep the newest few
            del self._sel[key]

    def _on_prompt(self, value) -> None:
        try:
            prompts = parse_prompts(value)
            soft = inst = None
            if is_message(value):
                _, body = decode(value)
                if isinstance(body, Mapping):
                    soft, inst = body.get("soft_channels"), body.get("instance_prompts")
            if not prompts:
                return
            self._select(prompts, soft, inst)
            if self.bank.request(prompts):
                _log(f"prompt update queued: {prompts}")
        except Exception as e:  # noqa: BLE001
            _log(f"WARN bad prompt update: {e}")

    # ------------------------------------------------------------- hot path
    def _run(self, frames: list[dict], t_recv: float, src_meta: dict) -> None:
        if len(frames) != self.batch_n:
            _log(f"WARN skip: got {len(frames)} cameras, engine batch is {self.batch_n}")
            return
        snap: PromptSet | None = self.bank.current()
        if snap is None:
            return
        shapes = {f["rgb"].shape[:2] for f in frames}
        if len(shapes) != 1:
            _log(f"WARN skip: mismatched image shapes {shapes}")
            return
        H, W = next(iter(shapes))
        soft_names, inst_names = self._sel.get(snap.prompts, (None, None))
        soft_idx = [snap.prompts.index(p) for p in (soft_names if soft_names is not None else snap.prompts)]
        inst_idx = [snap.prompts.index(p) for p in (inst_names if inst_names is not None else snap.prompts)]

        with torch.inference_mode():
            u8 = torch.from_numpy(np.stack([f["rgb"] for f in frames])).cuda()
            x, lb = letterbox_gpu(u8)
            feats = self.enc(x)
            soft, _conf, box, score, coef, proto = self.dec(*feats, snap.cond)
            s, top, left = lb
            nh, nw = int(round(H * s)), int(round(W * s))
            r0, r1 = top // STRIDE, -(-(top + nh) // STRIDE)
            c0, c1 = left // STRIDE, -(-(left + nw) // STRIDE)
            torch.cuda.synchronize()  # so the stage times below are honest (the copies below would wait for the GPU anyway)
            t_dec = time.perf_counter()

            sidx = torch.as_tensor(soft_idx, device=soft.device)
            maps = soft[:, sidx][:, :, r0:r1, c0:c1].half().cpu().numpy()  # [B,C,h,w]
            box_np, score_np = box.cpu().numpy(), score.cpu().numpy()
            t_d2h = time.perf_counter()

            cams_masks, cams_soft = [], []
            for b, f in enumerate(frames):
                keep = [(pi, i) for pi in inst_idx for i in select(box_np[b, pi], score_np[b, pi], self.conf, self.iou)]
                keep.sort(key=lambda t: -score_np[b, t[0], t[1]])
                n = len(keep)
                if n:
                    pi_t = torch.as_tensor([t[0] for t in keep], device=box.device)
                    i_t = torch.as_tensor([t[1] for t in keep], device=box.device)
                    m = full_res_masks(coef[b][pi_t, i_t], box[b][pi_t, i_t], proto[b], (H, W), lb, STRIDE)
                    m = m.to(torch.uint8).cpu().numpy()
                else:
                    m = np.zeros((0, H, W), np.uint8)
                bx = np.array([box_np[b, p, i] for p, i in keep], np.float32).reshape(n, 4)
                bx = (bx - np.array([left, top, left, top], np.float32)) / s
                bx = np.clip(bx, 0, [W, H, W, H]).astype(np.float32)
                cams_masks.append(
                    {
                        "name": str(f["name"]),
                        "stamp": float(f["stamp"]),
                        "height": H,
                        "width": W,
                        "masks": m,
                        "prompt_idx": np.array([t[0] for t in keep], np.int32),
                        "scores": np.array([score_np[b, p, i] for p, i in keep], np.float32),
                        "boxes": bx,
                    }
                )
                entry = {"name": str(f["name"]), "stamp": float(f["stamp"]), "height": maps.shape[2], "width": maps.shape[3], "maps": maps[b]}
                K = f.get("intrinsics")
                if K is not None:
                    entry["K"] = grid_intrinsics(np.asarray(K, np.float64).reshape(3, 3), lb, (r0, c0))
                elif not self._warned_k:
                    _log("WARN camera frames carry no intrinsics: soft_maps are sent without K")
                    self._warned_k = True
                if f.get("extrinsics") is not None:
                    entry["extrinsics"] = np.asarray(f["extrinsics"], np.float64)
                cams_soft.append(entry)
            t_mask = time.perf_counter()

        stamp = float(frames[0]["stamp"])
        meta = {k: src_meta[k] for k in ("t_src_perf", "stamp_sec", "stamp_nanosec", "frame_ids", "n_cams") if k in src_meta}
        meta.update({"stamp": stamp, "prompt_version": int(snap.version), "n_cams": len(frames)})
        msg_masks = encode_seg_masks(stamp=stamp, prompts=list(snap.prompts), prompt_version=snap.version, cameras=cams_masks)
        msg_soft = encode_soft_maps(
            stamp=stamp, channels=[snap.prompts[i] for i in soft_idx], prompt_version=snap.version, cameras=cams_soft
        )
        t_pub = time.perf_counter()  # right before the first publish (messages already encoded)
        meta.update(
            {
                "encoder_decoder_ms": (t_dec - t_recv) * 1000,
                "d2h_ms": (t_d2h - t_dec) * 1000,
                "instance_ms": (t_mask - t_d2h) * 1000,
                "encode_ms": (t_pub - t_mask) * 1000,
                "n_instances": int(sum(len(c["scores"]) for c in cams_masks)),
                "node_ms": (t_pub - t_recv) * 1000,
            }
        )
        self.dora.send_output("masks", msg_masks, meta)
        self.dora.send_output("soft_maps", msg_soft, meta)

    # --------------------------------------------------------------- inputs
    def _on_camera_frame(self, input_id: str, event) -> None:
        t_recv = time.perf_counter()
        try:
            frame = decode_camera_frame(event["value"])
        except WireError as e:
            _log(f"WARN {input_id}: {e}")
            return
        if self._sync is None:  # auto mode: first camera seen leads
            self._sync = LatestFrameSync([input_id])
            _log(f"auto camera_inputs: leader={input_id}")
        if input_id not in self._sync.cameras:
            if len(self._sync.cameras) >= self.batch_n:
                return
            self._sync.cameras.append(input_id)
            _log(f"auto camera_inputs: + {input_id}")
        frame.setdefault("name", input_id)
        batch = self._sync.push(input_id, frame)
        if batch is not None:
            self._run(batch, t_recv, {"t_src_perf": t_recv})

    def _on_rgb(self, event) -> None:
        t_recv = time.perf_counter()
        meta = dict(event.get("metadata") or {})
        try:
            rgbs = unpack_rgb_batch(event["value"], meta)
        except Exception as e:  # noqa: BLE001
            _log(f"WARN unpack rgb failed: {e}")
            return
        n = len(rgbs)
        names = [str(x) for x in (meta.get("frame_ids") or [])]
        names += [f"cam{i}" for i in range(len(names), n)]
        stamps = meta.get("stamp_list") or [
            join_stamp(int(a), int(b)) for a, b in zip(meta.get("stamp_sec_list") or [], meta.get("stamp_nanosec_list") or [])
        ]
        stamps = list(stamps) + [0.0] * (n - len(stamps))
        frames = [{"name": names[i], "rgb": rgbs[i], "stamp": float(stamps[i])} for i in range(n)]
        self._run(frames, t_recv, meta)

    def run(self) -> None:
        try:
            for event in self.dora:
                if event is None or event.get("type") == "STOP":
                    break
                if event.get("type") != "INPUT":
                    continue
                eid = str(event.get("id"))
                if eid == "prompt":
                    self._on_prompt(event["value"])
                elif eid == "rgb":
                    self._on_rgb(event)
                elif is_camera_input(eid, self.camera_inputs):
                    self._on_camera_frame(eid, event)
        finally:
            self.bank.close()


def main():
    YoloeNode(load_seg_config()).run()


if __name__ == "__main__":
    main()
