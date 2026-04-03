"""
Task 5: Streamlit dashboard — telemetry snapshot, RUL series, latest diagnostic text.

Reads `data/edge_state.json` produced by `python -m edge.aggregator` (MQTT → Sentry → orchestration).
Auto-refreshes every ~1.5 s.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import Settings


def _load_state(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def main() -> None:
    st.set_page_config(page_title="EAMS-Lite Dashboard", layout="wide")
    settings = Settings()
    st.title("EAMS-Lite — IIoT predictive maintenance")
    st.caption("Telemetry and RUL from edge aggregator; Tier 2 diagnostic when RUL enters the danger zone.")

    state = _load_state(settings.edge_state_path)
    col_a, col_b = st.columns((1, 1))

    with col_a:
        st.subheader("Live telemetry (last MQTT sample)")
        lt = state.get("last_telemetry")
        if lt and isinstance(lt, dict):
            st.metric("Cycle", lt.get("cycle", "—"))
            st.metric("Unit", lt.get("unit_id", "—"))
            sensors = lt.get("sensors") or {}
            st.json(sensors)
        else:
            st.info(
                "No telemetry yet. Start Mosquitto, run `python -m mqtt.sensor_simulator`, "
                "then `python -m edge.aggregator` from the project root."
            )

    with col_b:
        st.subheader("Tier 1 — Predicted RUL")
        st.metric("Current RUL (cycles)", f"{float(state.get('rul_current', 0) or 0):.2f}")
        hist = state.get("rul_history") or []
        if hist:
            rows = [{"t": h[0], "rul": h[1]} for h in hist if isinstance(h, (list, tuple)) and len(h) >= 2]
            if rows:
                chart_df = pd.DataFrame(rows).set_index("t")
                st.line_chart(chart_df, height=280)
        if state.get("expert_busy"):
            st.warning("Tier 2 Expert is generating a report (CPU spike expected).")

    st.subheader("Tier 2 — Diagnostic report")
    diag = state.get("last_diagnostic") or ""
    if diag:
        st.markdown(diag)
    else:
        st.markdown("_No diagnostic yet. When RUL drops below the danger threshold, the Expert runs once per cooldown period._")

    st.divider()
    st.caption(
        f"State file: `{settings.edge_state_path}` · Updated: {state.get('updated_at', '—')} · "
        f"Danger threshold: {settings.rul_danger_threshold} cycles"
    )

    time.sleep(1.5)
    st.rerun()


if __name__ == "__main__":
    main()
