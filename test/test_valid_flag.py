"""The camera "valid" flag (false: a blank image, use nothing of it) survives both messages."""

import numpy as np

from perception_models.dora_io import decode, decode_camera_frame, encode


def test_valid_flag_survives_the_wire():
    for v in (True, False):
        f = decode_camera_frame(encode("camera_frame", {"name": "a", "rgb": np.zeros((4, 6, 3), np.uint8), "stamp": 1.0, "valid": v}))
        assert bool(f.get("valid", True)) is v
        _, out = decode(encode("mask_bits", {"cameras": [{"name": "a", "valid": bool(f["valid"])}]}))
        assert bool(out["cameras"][0]["valid"]) is v
