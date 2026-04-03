"""
Task 1: Sensor simulator — publishes JSON telemetry at 1 Hz to local Mosquitto.

Optional CSV: NASA C-MAPSS train_FD001.txt–style (space-separated, RUL column optional).
Without CSV, uses a synthetic degradation trajectory + noise for all 21 channels.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from config.settings import Settings
from mqtt.schema import SENSOR_KEYS, TelemetryPayload


def _load_cycles_from_csv(path: Path, max_cycles: int | None) -> list[dict[str, float]]:
    """Load rows as dicts with s1..s21 from C-MAPSS-style CSV/space file."""
    rows: list[dict[str, float]] = []
    with path.open(newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = " " if sample.count(" ") > sample.count(",") else ","
        reader = csv.reader(f, delimiter=delim)
        header = next(reader, None)
        if not header:
            return rows
        # Normalize header names
        cols = [h.strip() for h in header]
        # Typical: unit, time, s1..s21, ...
        idx_map: dict[str, int] = {}
        for i, name in enumerate(cols):
            key = name.lower()
            if key.startswith("s") and key[1:].isdigit():
                idx_map[key] = i
            elif name.isdigit() and f"s{name}" in SENSOR_KEYS:
                idx_map[f"s{name}"] = i
        for raw in reader:
            if not raw or len(raw) < 2:
                continue
            sensors: dict[str, float] = {}
            for sk in SENSOR_KEYS:
                j = idx_map.get(sk)
                if j is not None and j < len(raw):
                    try:
                        sensors[sk] = float(raw[j])
                    except ValueError:
                        sensors[sk] = 0.0
                else:
                    sensors[sk] = 0.0
            if any(sensors.values()):
                rows.append(sensors)
            if max_cycles and len(rows) >= max_cycles:
                break
    return rows


def _synthetic_sensors(cycle: int, total_hint: int = 200) -> dict[str, float]:
    """Smooth synthetic multi-sensor trajectory (degradation phase)."""
    t = cycle / max(total_hint, 1)
    base = {}
    for i, sk in enumerate(SENSOR_KEYS):
        phase = (i % 7) * 0.3
        # Sensor 11 rises, 14 drops in late phase (signature hints)
        if sk == "s11":
            base[sk] = 0.5 + 0.4 * t**2 + 0.02 * math.sin(cycle * 0.1)
        elif sk == "s14":
            base[sk] = 0.8 - 0.35 * t**1.5 + 0.02 * math.cos(cycle * 0.08)
        else:
            base[sk] = 0.3 + 0.2 * math.sin(t * math.pi + phase) + 0.15 * t * (i % 3) / 3.0
    return base


def main() -> None:
    p = argparse.ArgumentParser(description="EAMS-Lite MQTT sensor simulator (1 Hz)")
    p.add_argument("--unit-id", default=None, help="Override unit id")
    p.add_argument("--csv", type=Path, default=None, help="C-MAPSS-style data file")
    p.add_argument("--max-cycles", type=int, default=None)
    p.add_argument("--loop", action="store_true", help="Loop CSV or synthetic forever")
    args = p.parse_args()

    settings = Settings()
    unit_id = args.unit_id or settings.default_unit_id
    topic = settings.sensors_topic(unit_id)

    cycles_data: list[dict[str, float]] | None = None
    if args.csv and args.csv.exists():
        cycles_data = _load_cycles_from_csv(args.csv, args.max_cycles)
        if not cycles_data:
            print("CSV produced no rows; falling back to synthetic.")

    client = mqtt.Client(client_id=f"{settings.mqtt_client_id_prefix}-sim-{unit_id}", protocol=mqtt.MQTTv311)
    client.connect(settings.mqtt_host, settings.mqtt_port, keepalive=60)
    client.loop_start()

    cycle = 0
    try:
        while True:
            if cycles_data:
                idx = cycle % len(cycles_data)
                sensors = {k: cycles_data[idx].get(k, 0.0) for k in SENSOR_KEYS}
                if not args.loop and cycle >= len(cycles_data):
                    break
            else:
                sensors = _synthetic_sensors(cycle)

            payload = TelemetryPayload(
                unit_id=unit_id,
                cycle=cycle,
                timestamp_unix=time.time(),
                sensors=sensors,
            )
            client.publish(topic, payload.to_json_bytes(), qos=0, retain=False)
            cycle += 1
            time.sleep(1.0)
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
