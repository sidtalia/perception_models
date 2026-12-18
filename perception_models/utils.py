"""ROS helpers shared by hound_core nodes (perception math lives in perception_models)."""

from __future__ import annotations

import numpy as np


def to_image(bridge, array: np.ndarray, encoding: str, header):
    """cv2_to_imgmsg + stamp with the given header, in one call."""
    msg = bridge.cv2_to_imgmsg(array, encoding=encoding)
    msg.header = header
    return msg


def stamp_key(sec: int, nanosec: int) -> int:
    """Pack a ROS time into a single int key (for matching frames by stamp)."""
    return int(sec) * 1_000_000_000 + int(nanosec)


def append_timing(path: str, stage: str, ms: float) -> None:
    """Append ``stage ms`` to a log. One short line, so concurrent writers stay intact."""
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"{stage} {ms:.3f}\n")
