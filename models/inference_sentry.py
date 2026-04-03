"""
Task 2: Tier 1 Sentry — sliding window 30×21, ~50 ms TFLite INT8 inference, single RUL scalar.

Between 1 Hz MQTT samples the same window is re-evaluated every 50 ms (hold-last value),
matching the plan's inference cadence vs publish rate.

Optional env EAMS_PROFILE_SENTRY=1 logs per-inference ms (for CPU profiling).
"""
from __future__ import annotations

import os
import time
from collections import deque
from pathlib import Path
from typing import Deque

import numpy as np

from config.settings import Settings
from mqtt.schema import SENSOR_KEYS

try:
    import tflite_runtime.interpreter as tflite  # type: ignore
except ImportError:
    import tensorflow as _tf

    tflite = _tf.lite


class SlidingWindow:
    """Maintains last N cycles of 21 sensors (oldest → newest)."""

    def __init__(self, cycles: int = 30, num_sensors: int = 21) -> None:
        self.cycles = cycles
        self.num_sensors = num_sensors
        self._rows: Deque[np.ndarray] = deque(maxlen=cycles)

    def push(self, sensors: dict[str, float]) -> None:
        row = np.array([float(sensors[k]) for k in SENSOR_KEYS], dtype=np.float32)
        self._rows.append(row)

    def ready(self) -> bool:
        return len(self._rows) >= self.cycles

    def as_tensor(self) -> np.ndarray:
        """Shape (1, 30, 21) float32."""
        mat = np.stack(list(self._rows)[-self.cycles :], axis=0)
        return np.expand_dims(mat, axis=0)


class SentryInference:
    def __init__(self, model_path: Path | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        path = self.settings.tflite_model_path if model_path is None else Path(model_path)
        self._path = path
        self._interpreter: tflite.Interpreter | None = None
        self._in_idx: int = 0
        self._out_idx: int = 0
        self._in_quant: tuple[float, int] = (1.0, 0)
        self._out_quant: tuple[float, int] = (1.0, 0)
        self._use_heuristic = True
        if path.exists():
            try:
                self._interpreter = tflite.Interpreter(model_path=str(path), num_threads=2)
                self._interpreter.allocate_tensors()
                inp = self._interpreter.get_input_details()[0]
                out = self._interpreter.get_output_details()[0]
                self._in_idx = inp["index"]
                self._out_idx = out["index"]
                iq = inp.get("quantization") or (0.0, 0)
                oq = out.get("quantization") or (0.0, 0)
                self._in_quant = (float(iq[0]) if iq[0] else 1.0, int(iq[1]) if len(iq) > 1 else 0)
                self._out_quant = (float(oq[0]) if oq[0] else 1.0, int(oq[1]) if len(oq) > 1 else 0)
                self._use_heuristic = False
            except Exception:
                self._interpreter = None
                self._use_heuristic = True

    def predict_rul(self, window_tensor: np.ndarray) -> float:
        """window_tensor float32 shape (1, 30, 21). Returns non-negative RUL-like scalar."""
        profile = os.environ.get("EAMS_PROFILE_SENTRY", "").lower() in ("1", "true", "yes")
        t0 = time.perf_counter()
        if self._interpreter is None:
            rul = float(self._heuristic_rul(window_tensor))
        else:
            rul = float(self._tflite_forward(window_tensor))
        if profile:
            ms = (time.perf_counter() - t0) * 1000.0
            print(f"[sentry] inference_ms={ms:.3f}")
        return max(0.0, rul)

    def _tflite_forward(self, window_tensor: np.ndarray) -> float:
        assert self._interpreter is not None
        scale, zp = self._in_quant
        if scale != 1.0 or zp != 0:
            q = np.round(window_tensor / scale + zp).clip(-128, 127).astype(np.int8)
        else:
            q = window_tensor.astype(np.float32)
        self._interpreter.set_tensor(self._in_idx, q)
        self._interpreter.invoke()
        raw = self._interpreter.get_tensor(self._out_idx)
        oscl, ozp = self._out_quant
        # raw may come out as a (1, 1) tensor; convert safely to scalar.
        if raw.dtype == np.int8 or raw.dtype == np.uint8:
            real = (raw.astype(np.float32) - float(ozp)) * float(oscl)
        else:
            real = raw.astype(np.float32)
        return float(real.reshape(-1)[0])

    @staticmethod
    def _heuristic_rul(window_tensor: np.ndarray) -> float:
        """Placeholder RUL when .tflite missing: late-phase emphasis on s11↑ s14↓."""
        w = window_tensor.reshape(30, 21)
        s11 = w[:, 10].mean()
        s14 = w[:, 13].mean()
        stress = s11 * 40.0 + (1.0 - s14) * 35.0
        return float(np.clip(120.0 - stress, 0.0, 125.0))
