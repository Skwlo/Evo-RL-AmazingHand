from __future__ import annotations

from collections.abc import Sequence

import numpy as np


HAND_MOTOR_IDS = (1, 2, 3, 4, 5, 6, 7, 8)
HAND_PERCENT_KEY = "hand_percent"
THUMB_MOTOR_INDICES = (6, 7)
DEFAULT_THUMB_CLOSE_BIAS_DEG = (0.0, 0.0)


def clamp_hand_percent(percent: float) -> float:
    return float(np.clip(percent, 0.0, 100.0))


def hand_percent_to_joint_positions(
    percent: float,
    middle_positions: Sequence[float],
    open_offsets: Sequence[float],
    close_offsets: Sequence[float],
    thumb_close_bias: Sequence[float] | None = None,
) -> list[float]:
    # hand_percent follows LeRobot gripper semantics: 100=open, 0=closed.
    alpha = 1.0 - (clamp_hand_percent(percent) / 100.0)
    effective_close_offsets = list(map(float, close_offsets))
    bias = DEFAULT_THUMB_CLOSE_BIAS_DEG if thumb_close_bias is None else tuple(thumb_close_bias)
    if len(bias) != 2:
        raise ValueError("thumb_close_bias must contain 2 values")
    for index, delta in zip(THUMB_MOTOR_INDICES, bias, strict=False):
        effective_close_offsets[index] += float(delta)
    return [
        float(middle + open_offset + (close_offset - open_offset) * alpha)
        for middle, open_offset, close_offset in zip(
            middle_positions,
            open_offsets,
            effective_close_offsets,
            strict=False,
        )
    ]


def joint_positions_to_hand_percent(
    positions: Sequence[float],
    middle_positions: Sequence[float],
    open_offsets: Sequence[float],
    close_offsets: Sequence[float],
    thumb_close_bias: Sequence[float] | None = None,
) -> float:
    effective_close_offsets = list(map(float, close_offsets))
    bias = DEFAULT_THUMB_CLOSE_BIAS_DEG if thumb_close_bias is None else tuple(thumb_close_bias)
    if len(bias) != 2:
        raise ValueError("thumb_close_bias must contain 2 values")
    for index, delta in zip(THUMB_MOTOR_INDICES, bias, strict=False):
        effective_close_offsets[index] += float(delta)

    alphas: list[float] = []
    for pos, middle, open_offset, close_offset in zip(
        positions,
        middle_positions,
        open_offsets,
        effective_close_offsets,
        strict=False,
    ):
        span = close_offset - open_offset
        if abs(span) < 1e-9:
            continue
        alphas.append((float(pos) - (float(middle) + float(open_offset))) / float(span))

    if not alphas:
        return 0.0

    close_alpha = float(np.mean(alphas))
    return clamp_hand_percent((1.0 - close_alpha) * 100.0)
