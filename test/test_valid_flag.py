"""The YOLOE step with a fake network that sees one object in every image: a blank camera (valid false) must fill the
batch, give no objects, and pass its flag on in every output."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensorrt")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from perception_models.dora_io import decode, decode_camera_frame, encode  # noqa: E402
from perception_models.dora_yoloe import YoloeNode  # noqa: E402


def fake_decoder(x, _cond):
    b, _, h, w = x.shape
    one = torch.ones((b, 1, 1), device="cuda")
    box = torch.tensor([0.0, 0.0, w, h], device="cuda").expand(b, 1, 1, 4)
    return (one[..., None].expand(b, 1, h // 4, w // 4), None, box, 0.9 * one, one[..., None].expand(b, 1, 1, 32),
            one[..., None].expand(b, 32, h // 4, w // 4))


def test_blank_camera_gives_no_objects_and_keeps_its_flag():
    sent = {}
    node = object.__new__(YoloeNode)
    node.__dict__.update(
        batch_n=3, conf=0.25, iou=0.7, conf_by={}, send={"masks", "soft_maps", "mask_bits"}, inst_prompts={"person"},
        _sel={}, _warned_k=False, bank=SimpleNamespace(current=lambda: SimpleNamespace(prompts=("person",), version=1, cond=None)),
        enc=lambda x: (x,), dec=fake_decoder, health=SimpleNamespace(add=lambda *_: None, send=lambda: None),
        dora=SimpleNamespace(send_output=lambda name, msg, meta: sent.update({name: decode(msg)[1]})),
    )
    body = {"rgb": np.zeros((360, 640, 3), np.uint8), "stamp": 1.0, "intrinsics": np.eye(3)}
    flags = {"front": {"valid": False}, "left": {"valid": True}, "right": {}}  # no flag = valid
    node._run([decode_camera_frame(encode("camera_frame", body | {"name": n} | f)) for n, f in flags.items()], 0.0, {})
    for name in ("masks", "soft_maps", "mask_bits"):
        assert [bool(c["valid"]) for c in sent[name]["cameras"]] == [False, True, True], name
    assert [len(c["scores"]) for c in sent["masks"]["cameras"]] == [0, 1, 1]
    assert [bool(c["bits"].any()) for c in sent["mask_bits"]["cameras"]] == [False, True, True]
    assert [bool(c["inst"].any()) for c in sent["mask_bits"]["cameras"]] == [False, True, True]
