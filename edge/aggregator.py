"""
Edge aggregator: MQTT telemetry → sliding window → Sentry (~50 ms) → Danger Zone → Tier 2 (async).

Writes `data/edge_state.json` for the Streamlit dashboard and publishes optional MQTT topics
`eams/rul/{unit}` and `eams/diagnostic/{unit}`.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque

import paho.mqtt.client as mqtt

from config.settings import Settings
from models.inference_sentry import SentryInference, SlidingWindow
from mqtt.schema import parse_telemetry_json
from orchestration.danger_zone import AlertPayload, evaluate_danger_zone
from rag.expert_loop import run_diagnostic_report


class EdgeAggregator:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.unit_id = self.settings.default_unit_id
        self.window = SlidingWindow(self.settings.window_cycles, self.settings.num_sensors)
        self.sentry = SentryInference(settings=self.settings)
        self._lock = threading.Lock()
        self._latest_telem: dict[str, Any] | None = None
        self._rul_current: float = 0.0
        self._rul_history: Deque[tuple[float, float]] = deque(maxlen=600)
        self._diagnostic: str = ""
        self._expert_busy = threading.Event()
        self._last_expert_ts: float = 0.0
        self._expert_cooldown_s: float = 90.0
        self.settings.edge_state_path.parent.mkdir(parents=True, exist_ok=True)

        self._mqtt = mqtt.Client(
            client_id=f"{self.settings.mqtt_client_id_prefix}-agg-{self.unit_id}",
            protocol=mqtt.MQTTv311,
        )
        self._mqtt.on_connect = self._on_connect
        self._mqtt.on_message = self._on_message

    def _on_connect(self, client: mqtt.Client, _userdata, _flags, rc: int) -> None:
        if rc == 0:
            client.subscribe(self.settings.sensors_topic(self.unit_id), qos=0)

    def _on_message(self, _client: mqtt.Client, _userdata, msg: mqtt.MQTTMessage) -> None:
        try:
            telem = parse_telemetry_json(msg.payload)
            with self._lock:
                self._latest_telem = {
                    "unit_id": telem.unit_id,
                    "cycle": telem.cycle,
                    "timestamp_unix": telem.timestamp_unix,
                    "sensors": telem.sensors,
                }
                self.window.push(telem.sensors)
        except Exception:
            pass

    def _sentry_tick(self) -> None:
        interval = max(1, self.settings.sentry_interval_ms) / 1000.0
        while not getattr(self, "_stop", False):
            t0 = time.time()
            with self._lock:
                ready = self.window.ready()
                tensor = self.window.as_tensor() if ready else None
                telem = dict(self._latest_telem) if self._latest_telem else None
            if ready and tensor is not None:
                rul = self.sentry.predict_rul(tensor)
                now = time.time()
                with self._lock:
                    self._rul_current = rul
                    self._rul_history.append((now, rul))
                try:
                    self._mqtt.publish(
                        self.settings.rul_topic(self.unit_id),
                        json.dumps({"rul": rul, "unit_id": self.unit_id, "ts": now}),
                        qos=0,
                        retain=False,
                    )
                except Exception:
                    pass
                if telem is not None:
                    alert = evaluate_danger_zone(
                        rul=rul,
                        unit_id=str(telem["unit_id"]),
                        latest_sensors=telem["sensors"],
                        window_tensor=tensor,
                        rul_threshold=self.settings.rul_danger_threshold,
                        strict_signature=False,
                    )
                    if alert is not None and not self._expert_busy.is_set():
                        now = time.time()
                        if now - self._last_expert_ts >= self._expert_cooldown_s:
                            self._last_expert_ts = now
                            self._spawn_expert(alert)
            elapsed = time.time() - t0
            time.sleep(max(0.0, interval - elapsed))

    def _spawn_expert(self, alert: AlertPayload) -> None:
        def job() -> None:
            self._expert_busy.set()
            try:
                text = run_diagnostic_report(alert, self.settings)
                with self._lock:
                    self._diagnostic = text
                self._mqtt.publish(
                    self.settings.diagnostic_topic(self.unit_id),
                    text.encode("utf-8"),
                    qos=0,
                    retain=True,
                )
            finally:
                self._expert_busy.clear()

        threading.Thread(target=job, daemon=True).start()

    def _snapshot_loop(self) -> None:
        while not getattr(self, "_stop", False):
            self._write_state()
            time.sleep(0.5)

    def _write_state(self) -> None:
        path: Path = self.settings.edge_state_path
        with self._lock:
            payload = {
                "unit_id": self.unit_id,
                "last_telemetry": self._latest_telem,
                "rul_current": self._rul_current,
                "rul_history": list(self._rul_history)[-200:],
                "last_diagnostic": self._diagnostic,
                "expert_busy": self._expert_busy.is_set(),
                "updated_at": time.time(),
            }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def run(self) -> None:
        self._stop = False
        self._mqtt.connect(self.settings.mqtt_host, self.settings.mqtt_port, keepalive=60)
        self._mqtt.loop_start()
        t_sentry = threading.Thread(target=self._sentry_tick, daemon=True)
        t_snap = threading.Thread(target=self._snapshot_loop, daemon=True)
        t_sentry.start()
        t_snap.start()
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            self._stop = True
            self._mqtt.loop_stop()
            self._mqtt.disconnect()


def main() -> None:
    EdgeAggregator().run()


if __name__ == "__main__":
    main()
