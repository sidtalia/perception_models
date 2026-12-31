#!/usr/bin/env python3
"""YOLOE-26 open-vocabulary node (dora only, no ROS): camera frames -> soft maps + instance masks.

One process runs the whole chain on the GPU: letterbox -> TensorRT encoder -> TensorRT soft decoder
(top-n anchors per prompt, see ``scripts/export_yoloe_soft_onnx.py``) -> outputs.

Inputs:

* camera inputs listed in ``camera_inputs`` (default: every input whose id starts with ``image`` or
  ``cam_``): self-describing ``camera_frame`` messages. Latest-frame sync: the node runs when the
  leader (first camera) delivers a frame and every camera has one. The engines have a fixed batch
  (``yoloe_batch_n``, default 3), so the number of cameras must match. A camera that gives no images sends blank
  frames with ``valid`` false: they fill the batch, give no objects, and the flag goes out with that camera's result.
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

* ``health``: ``diagnostics`` message, p50 and p95 of the steps (``dora_io.Health``).

* ``mask_bits``: ``mask_bits`` message (``dora_io.encode_mask_bits``), the instance masks of the first 64
  prompts on the soft-map grid, one uint64 per pixel (bit c = prompt c). Same instance rule as ``masks``
  (score >= ``inst_conf``, box NMS ``inst_iou``, mask logit > 0 inside the box), same grid and ``K`` as
  ``soft_maps``. Sent only when listed in ``outputs``. With config ``instance_word_prompts`` (a list of prompts, e.g.
  ``[person, bicycle, car, truck]``) each camera also carries ``inst``, uint64 ``[H,W]``: the instance word (see
  :func:`grid_instances`; 4 slots of ``(prompt << 10) | id``, best score first), and ``instances`` (``id``,
  ``prompt_idx``, ``score``, ``box`` xyxy on the grid). Ids are per camera frame, not tracks.

Config keys: ``prompts, soft_k, yoloe_weights, yoloe_soft_decoder, yoloe_trt_encoder, yoloe_batch_n,
camera_inputs, soft_channels, instance_prompts, inst_conf, inst_conf_by_prompt, inst_iou, instance_word_prompts, outputs`` (default
``["masks", "soft_maps"]``; any of ``masks, soft_maps, mask_bits``; outputs not listed are neither computed nor sent).

``inst_conf_by_prompt``: per-prompt instance score thresholds (for ``masks`` and ``mask_bits``), a mapping
``{prompt: threshold}`` or the path of a TSV file with ``prompt<TAB>threshold`` lines (as written by the RLG
``mask64_search.py tune`` step). Prompts not listed use ``inst_conf``. A prompt update message body may carry the
same mapping under ``inst_conf_by_prompt``; it is merged into the current one.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

import numpy as np
import torch

from dora import Node

from perception_models.dora_io import (
    Health,
    LatestFrameSync,
    WireError,
    decode,
    decode_camera_frame,
    encode_mask_bits,
    encode_seg_masks,
    encode_soft_maps,
    is_camera_input,
    is_message,
    join_stamp,
    load_seg_config,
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


MAX_BITS = 64  # mask_bits: one uint64 per pixel


def _grid_masks(keep, box, coef, proto) -> torch.Tensor:
    """Masks of the kept instances on the decoder grid: ``keep`` = [(prompt_idx, anchor_idx)] -> bool [M, ph, pw]
    (mask logit > 0 and the cell centre inside the box, as SoftDecoder)."""
    ph, pw = proto.shape[1:]
    pi = torch.as_tensor([p for p, _ in keep], device=proto.device)
    ii = torch.as_tensor([i for _, i in keep], device=proto.device)
    logit = torch.einsum("mc,chw->mhw", coef[pi, ii].float(), proto.float())
    b = box[pi, ii].float()
    ys = (torch.arange(ph, device=proto.device, dtype=torch.float32) + 0.5) * STRIDE
    xs = (torch.arange(pw, device=proto.device, dtype=torch.float32) + 0.5) * STRIDE
    inside = (ys[None, :, None] >= b[:, 1, None, None]) & (ys[None, :, None] < b[:, 3, None, None]) \
        & (xs[None, None, :] >= b[:, 0, None, None]) & (xs[None, None, :] < b[:, 2, None, None])
    return (logit > 0) & inside


def grid_bits(keep, box, coef, proto, crop, masks=None) -> torch.Tensor:
    """Instance masks on the decoder grid as bits. ``keep`` = [(prompt_idx, anchor_idx)] with prompt_idx < 64,
    ``box`` [k,n,4] (letterbox px, xyxy), ``coef`` [k,n,32], ``proto`` [32,h,w] of one image, ``crop`` = (r0, r1, c0, c1)
    -> int64 [r1-r0, c1-c0], bit p set where a kept instance of prompt p covers the cell (mask logit > 0 and the cell
    centre inside the box, as SoftDecoder). Bit 63 makes the value negative as int64; read it as uint64.
    ``masks``: the ``_grid_masks`` of ``keep`` when the caller already has them."""
    r0, r1, c0, c1 = crop
    ph, pw = proto.shape[1:]
    if not keep:
        return torch.zeros((r1 - r0, c1 - c0), dtype=torch.int64, device=proto.device)
    pi = torch.as_tensor([p for p, _ in keep], device=proto.device)
    m = (_grid_masks(keep, box, coef, proto) if masks is None else masks).int()
    per_prompt = torch.zeros((MAX_BITS, ph, pw), dtype=torch.int32, device=proto.device).index_add_(0, pi, m) > 0
    # distinct powers of two: the sum is the OR (bit 63 = -2**63 in int64, no overflow)
    weights = torch.bitwise_left_shift(torch.ones(MAX_BITS, dtype=torch.int64, device=proto.device),
                                       torch.arange(MAX_BITS, device=proto.device))
    bits = (per_prompt.long() * weights[:, None, None]).sum(0)
    return bits[r0:r1, c0:c1]


INST_SLOTS, INST_ID_BITS, INST_MAX_ID = 4, 10, 1023  # instance word: 4 x 16-bit slots = (prompt << 10) | id


def grid_instances(masks, prompts, crop) -> np.ndarray:
    """Instance word of ``mask_bits`` (the second 64 bits of a pixel). ``masks`` bool [M,ph,pw] of the instances that
    get an id, sorted best score first; ``prompts`` [M] their prompt indices (< 64). Instance m gets id m+1 (ids
    <= 1023, so M <= 1023). A pixel lists up to 4 covering instances, best score first: slot s = bits 16s..16s+15 =
    (prompt << 10) | id; 0 = empty. -> uint64 [r1-r0, c1-c0]."""
    r0, r1, c0, c1 = crop
    M = masks.shape[0]
    if M == 0:
        return np.zeros((r1 - r0, c1 - c0), np.uint64)
    m = masks[:, r0:r1, c0:c1].int()
    rank = torch.cumsum(m, 0) * m  # 1-based rank of the instance among those covering the pixel, 0 = not covering
    code = (torch.as_tensor(prompts, device=m.device, dtype=torch.int32) << INST_ID_BITS) \
        | torch.arange(1, M + 1, device=m.device, dtype=torch.int32)
    slots = torch.stack([((rank == s + 1).int() * code[:, None, None]).sum(0) for s in range(INST_SLOTS)])  # [4,h,w]
    sl = slots.cpu().numpy().astype(np.uint64)
    return sl[0] | (sl[1] << np.uint64(16)) | (sl[2] << np.uint64(32)) | (sl[3] << np.uint64(48))


def load_conf_by_prompt(v) -> dict[str, float]:
    """None -> {}; mapping -> {prompt: float}; str -> TSV file path with ``prompt<TAB>threshold`` lines."""
    if v is None:
        return {}
    if isinstance(v, Mapping):
        return {str(k): float(t) for k, t in v.items()}
    out = {}
    with open(str(v)) as fh:
        for line in fh:
            if line.strip():
                p, t = line.rstrip("\n").split("\t")
                out[p] = float(t)
    return out


def _log(msg: str) -> None:
    print(f"[dora_yoloe] {msg}", flush=True)


class YoloeNode:
    def __init__(self, cfg: dict, node: Node | None = None):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; the YOLOE node needs a GPU")
        self.cfg = cfg
        self.k = int(cfg["soft_k"])
        self.batch_n = int(cfg.get("yoloe_batch_n", 3))
        self.conf, self.iou = float(cfg.get("inst_conf", 0.25)), float(cfg.get("inst_iou", 0.7))
        self.conf_by = load_conf_by_prompt(cfg.get("inst_conf_by_prompt"))
        self.send = set(cfg.get("outputs") or ["masks", "soft_maps"])
        # mask_bits instance word (second 64 bits per pixel): which prompts get instance ids; None = no word sent
        ip = cfg.get("instance_word_prompts")
        self.inst_prompts = None if ip is None else {str(p) for p in ip}
        bad = self.send - {"masks", "soft_maps", "mask_bits"}
        if bad:
            raise ValueError(f"unknown outputs {sorted(bad)}")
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
        self.dora = node or Node()
        self.health = Health(self.dora, "yoloe")
        self._warned_k = False
        _log(f"up: k={self.k} batch_n={self.batch_n} cameras={self.camera_inputs or 'auto (image*/cam_*)'}")
        if self.conf_by:
            _log(f"per-prompt thresholds for {len(self.conf_by)} prompts; others {self.conf}")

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
                    if body.get("inst_conf_by_prompt") is not None:
                        self.conf_by = {**self.conf_by, **load_conf_by_prompt(body["inst_conf_by_prompt"])}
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
            gpu = [torch.cuda.Event(enable_timing=True) for _ in range(4)]  # GPU times, without waiting between the steps
            gpu[0].record()
            x, lb = letterbox_gpu(u8)
            gpu[1].record()
            feats = self.enc(x)
            gpu[2].record()
            soft, _conf, box, score, coef, proto = self.dec(*feats, snap.cond)
            gpu[3].record()
            s, top, left = lb
            nh, nw = int(round(H * s)), int(round(W * s))
            r0, r1 = top // STRIDE, -(-(top + nh) // STRIDE)
            c0, c1 = left // STRIDE, -(-(left + nw) // STRIDE)
            torch.cuda.synchronize()  # so the stage times below are honest (the copies below would wait for the GPU anyway)
            t_dec = time.perf_counter()

            want_soft, want_masks, want_bits = "soft_maps" in self.send, "masks" in self.send, "mask_bits" in self.send
            if want_soft:
                sidx = torch.as_tensor(soft_idx, device=soft.device)
                maps = soft[:, sidx][:, :, r0:r1, c0:c1].half().cpu().numpy()  # [B,C,h,w]
            box_np, score_np = box.cpu().numpy(), score.cpu().numpy()
            valid = [bool(f.get("valid", True)) for f in frames]
            score_np[[b for b, ok in enumerate(valid) if not ok]] = -1.0  # a blank image has no objects
            t_d2h = time.perf_counter()

            n_bits = min(MAX_BITS, len(snap.prompts))
            conf = [self.conf_by.get(p, self.conf) for p in snap.prompts]
            cams_masks, cams_soft, cams_bits = [], [], []
            for b, f in enumerate(frames):
                Kg = None
                K = f.get("intrinsics")
                if K is not None:
                    Kg = grid_intrinsics(np.asarray(K, np.float64).reshape(3, 3), lb, (r0, c0))
                elif not self._warned_k:
                    _log("WARN camera frames carry no intrinsics: soft_maps / mask_bits are sent without K")
                    self._warned_k = True
                if want_masks:
                    keep = [(pi, i) for pi in inst_idx for i in select(box_np[b, pi], score_np[b, pi], conf[pi], self.iou)]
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
                            "valid": valid[b],
                            "height": H,
                            "width": W,
                            "masks": m,
                            "prompt_idx": np.array([t[0] for t in keep], np.int32),
                            "scores": np.array([score_np[b, p, i] for p, i in keep], np.float32),
                            "boxes": bx,
                        }
                    )
                if want_soft:
                    entry = {"name": str(f["name"]), "stamp": float(f["stamp"]), "valid": valid[b], "height": maps.shape[2], "width": maps.shape[3], "maps": maps[b]}
                    if Kg is not None:
                        entry["K"] = Kg
                    if f.get("extrinsics") is not None:
                        entry["extrinsics"] = np.asarray(f["extrinsics"], np.float64)
                    cams_soft.append(entry)
                if want_bits:
                    kb = [(pi, i) for pi in range(n_bits) for i in select(box_np[b, pi], score_np[b, pi], conf[pi], self.iou)]
                    gm = _grid_masks(kb, box[b], coef[b], proto[b]) if kb else None
                    bits = grid_bits(kb, box[b], coef[b], proto[b], (r0, r1, c0, c1), gm).cpu().numpy().view(np.uint64)
                    entry = {"name": str(f["name"]), "stamp": float(f["stamp"]), "valid": valid[b], "height": bits.shape[0], "width": bits.shape[1],
                             "bits": bits, "n_instances": len(kb)}
                    if self.inst_prompts is not None:
                        # instance word: kept instances of the instance-word prompts, best score first, ids 1..
                        sel = sorted((j for j, (pi, _) in enumerate(kb) if snap.prompts[pi] in self.inst_prompts),
                                     key=lambda j: -score_np[b, kb[j][0], kb[j][1]])[:INST_MAX_ID]
                        ip = np.array([kb[j][0] for j in sel], np.int32)
                        entry["inst"] = grid_instances(gm[sel], ip, (r0, r1, c0, c1)) if sel else np.zeros_like(bits)
                        ib = np.array([box_np[b, kb[j][0], kb[j][1]] for j in sel], np.float32).reshape(-1, 4)
                        entry["instances"] = {
                            "id": np.arange(1, len(sel) + 1, dtype=np.int32),
                            "prompt_idx": ip,
                            "score": np.array([score_np[b, kb[j][0], kb[j][1]] for j in sel], np.float32),
                            # xyxy on the grid (same pixels as bits / K)
                            "box": (ib / STRIDE - np.array([c0, r0, c0, r0], np.float32)).astype(np.float32),
                        }
                    if Kg is not None:
                        entry["K"] = Kg
                    cams_bits.append(entry)
            t_mask = time.perf_counter()

        stamp = float(frames[0]["stamp"])
        meta = {k: src_meta[k] for k in ("t_src_perf", "stamp_sec", "stamp_nanosec", "frame_ids", "n_cams") if k in src_meta}
        meta.update({"stamp": stamp, "prompt_version": int(snap.version), "n_cams": len(frames)})
        msgs = {}
        if want_masks:
            msgs["masks"] = encode_seg_masks(stamp=stamp, prompts=list(snap.prompts), prompt_version=snap.version, cameras=cams_masks)
        if want_soft:
            msgs["soft_maps"] = encode_soft_maps(
                stamp=stamp, channels=[snap.prompts[i] for i in soft_idx], prompt_version=snap.version, cameras=cams_soft
            )
        if want_bits:
            msgs["mask_bits"] = encode_mask_bits(
                stamp=stamp, channels=list(snap.prompts[:n_bits]), prompt_version=snap.version, cameras=cams_bits
            )
        t_pub = time.perf_counter()  # right before the first publish (messages already encoded)
        meta.update(
            {
                "encoder_decoder_ms": (t_dec - t_recv) * 1000,
                "d2h_ms": (t_d2h - t_dec) * 1000,
                "instance_ms": (t_mask - t_d2h) * 1000,
                "encode_ms": (t_pub - t_mask) * 1000,
                "n_instances": int(sum(len(c["scores"]) for c in cams_masks)) if want_masks
                else int(sum(c["n_instances"] for c in cams_bits)),
                "node_ms": (t_pub - t_recv) * 1000,
            }
        )
        for name, msg in msgs.items():
            self.dora.send_output(name, msg, meta)
        for i, part in enumerate(("resize", "encoder", "decoder")):
            self.health.add(part, gpu[i].elapsed_time(gpu[i + 1]))
        self.health.add("pick the objects", meta["d2h_ms"] + meta["instance_ms"])
        self.health.add("all of it", (time.perf_counter() - t_recv) * 1000)
        self.health.send()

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


def main(node: Node | None = None):
    YoloeNode(load_seg_config(), node).run()


if __name__ == "__main__":
    main()
