"""
Task 3: Threshold orchestration — Danger Zone when predicted RUL < 20 cycles.

Optional strict mode: also require signature-of-death (s11 rising, s14 falling vs early window).
Signature metrics are always attached in `details` for Tier 2 context.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

Reason = Literal["rul_threshold", "signature", "both"]


@dataclass
class AlertPayload:
    rul: float
    unit_id: str
    sensor_snapshot: dict[str, float]
    reason: Reason
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_signature_death(window_30x21: np.ndarray, baseline_rows: int = 5) -> tuple[bool, dict[str, float]]:
    """Late window vs early baseline: s11 up and s14 down."""
    if window_30x21.shape[0] < 10:
        return False, {}
    early = window_30x21[:baseline_rows]
    late = window_30x21[-baseline_rows:]
    s11_early = float(early[:, 10].mean())
    s11_late = float(late[:, 10].mean())
    s14_early = float(early[:, 13].mean())
    s14_late = float(late[:, 13].mean())
    margin = 0.05
    s11_up = s11_late > s11_early + margin
    s14_down = s14_late < s14_early - margin
    meta = {
        "s11_early": s11_early,
        "s11_late": s11_late,
        "s14_early": s14_early,
        "s14_late": s14_late,
    }
    return bool(s11_up and s14_down), meta


def evaluate_danger_zone(
    rul: float,
    unit_id: str,
    latest_sensors: dict[str, float],
    window_tensor: np.ndarray,
    rul_threshold: float = 20.0,
    strict_signature: bool = False,
) -> AlertPayload | None:
    """
    Default: alert when RUL < threshold (primary spec).
    If strict_signature=True, require RUL < threshold AND signature-of-death.
    """
    w = window_tensor.reshape(30, 21)
    sig_ok, sig_meta = compute_signature_death(w)
    low_rul = rul < rul_threshold

    if strict_signature:
        if not (low_rul and sig_ok):
            return None
        reason: Reason = "both"
    else:
        if not low_rul:
            return None
        reason = "both" if sig_ok else "rul_threshold"

    return AlertPayload(
        rul=float(rul),
        unit_id=unit_id,
        sensor_snapshot=dict(latest_sensors),
        reason=reason,
        details={"signature_detected": sig_ok, "signature": sig_meta},
    )
