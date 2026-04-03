"""Central configuration for EAMS-Lite (broker, topics, paths)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    mqtt_host: str = field(default_factory=lambda: os.environ.get("EAMS_MQTT_HOST", "127.0.0.1"))
    mqtt_port: int = field(default_factory=lambda: int(os.environ.get("EAMS_MQTT_PORT", "1883")))
    mqtt_client_id_prefix: str = "eams"

    topic_sensors_template: str = "eams/sensors/{unit_id}"
    topic_rul_template: str = "eams/rul/{unit_id}"
    topic_diagnostic_template: str = "eams/diagnostic/{unit_id}"
    topic_alerts: str = "eams/alerts"

    default_unit_id: str = field(default_factory=lambda: os.environ.get("EAMS_UNIT_ID", "unit_fd001"))

    window_cycles: int = 30
    num_sensors: int = 21
    sentry_interval_ms: int = 50

    rul_danger_threshold: float = field(
        default_factory=lambda: float(os.environ.get("EAMS_RUL_THRESHOLD", "20"))
    )

    chroma_path: Path = field(default_factory=lambda: _ROOT / "data" / "chroma")
    manuals_path: Path = field(default_factory=lambda: _ROOT / "data" / "manuals")
    edge_state_path: Path = field(default_factory=lambda: _ROOT / "data" / "edge_state.json")

    tflite_model_path: Path = field(default_factory=lambda: _ROOT / "models" / "sentry_model.tflite")

    ollama_host: str = field(default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    ollama_model: str = field(default_factory=lambda: os.environ.get("EAMS_OLLAMA_MODEL", "phi3:mini"))

    nomic_model: str = field(
        default_factory=lambda: os.environ.get(
            "EAMS_NOMIC_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
    )
    rag_collection: str = "eams_manuals"
    rag_top_k: int = 5

    def sensors_topic(self, unit_id: str | None = None) -> str:
        return self.topic_sensors_template.format(unit_id=unit_id or self.default_unit_id)

    def rul_topic(self, unit_id: str | None = None) -> str:
        return self.topic_rul_template.format(unit_id=unit_id or self.default_unit_id)

    def diagnostic_topic(self, unit_id: str | None = None) -> str:
        return self.topic_diagnostic_template.format(unit_id=unit_id or self.default_unit_id)
