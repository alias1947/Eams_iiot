"""Shared JSON payload schema: 21 NASA C-MAPSS–style sensor channels + metadata."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

# FD001-style naming: 21 operational sensor channels (s1..s21)
SENSOR_KEYS: tuple[str, ...] = tuple(f"s{i}" for i in range(1, 22))


@dataclass
class TelemetryPayload:
    unit_id: str
    cycle: int
    timestamp_unix: float
    sensors: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for k in SENSOR_KEYS:
            self.sensors.setdefault(k, 0.0)

    def to_json_bytes(self) -> bytes:
        body = {
            "unit_id": self.unit_id,
            "cycle": self.cycle,
            "timestamp_unix": self.timestamp_unix,
            "sensors": {k: float(self.sensors[k]) for k in SENSOR_KEYS},
        }
        return json.dumps(body, separators=(",", ":")).encode("utf-8")

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "TelemetryPayload":
        sensors = d.get("sensors") or {}
        return TelemetryPayload(
            unit_id=str(d["unit_id"]),
            cycle=int(d["cycle"]),
            timestamp_unix=float(d["timestamp_unix"]),
            sensors={k: float(sensors.get(k, 0.0)) for k in SENSOR_KEYS},
        )


def parse_telemetry_json(raw: str | bytes) -> TelemetryPayload:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    d = json.loads(raw)
    return TelemetryPayload.from_dict(d)
