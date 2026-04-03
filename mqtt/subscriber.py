"""
Task 1: Raspberry Pi / edge subscriber — listens to eams/sensors/{unit_id} and prints JSON.

Run on the Pi with the same broker host (set EAMS_MQTT_HOST to broker IP).
"""
from __future__ import annotations

import argparse
import json
import sys

import paho.mqtt.client as mqtt

from config.settings import Settings
from mqtt.schema import parse_telemetry_json


def main() -> None:
    parser = argparse.ArgumentParser(description="EAMS-Lite MQTT telemetry subscriber")
    parser.add_argument("--unit-id", default=None)
    parser.add_argument("--json-pretty", action="store_true", help="Pretty-print parsed payload")
    args = parser.parse_args()

    settings = Settings()
    unit_id = args.unit_id or settings.default_unit_id
    topic = settings.sensors_topic(unit_id)

    def on_connect(client: mqtt.Client, _userdata, _flags, rc: int, _props=None) -> None:
        if rc == 0:
            client.subscribe(topic, qos=0)
            print(f"Subscribed to {topic}", file=sys.stderr)
        else:
            print(f"Connect failed rc={rc}", file=sys.stderr)

    def on_message(_client: mqtt.Client, _userdata, msg: mqtt.MQTTMessage) -> None:
        try:
            telem = parse_telemetry_json(msg.payload)
            if args.json_pretty:
                print(
                    json.dumps(
                        {
                            "unit_id": telem.unit_id,
                            "cycle": telem.cycle,
                            "timestamp_unix": telem.timestamp_unix,
                            "sensors": telem.sensors,
                        },
                        indent=2,
                    )
                )
            else:
                print(
                    f"cycle={telem.cycle} unit={telem.unit_id} "
                    f"s11={telem.sensors['s11']:.4f} s14={telem.sensors['s14']:.4f}"
                )
        except Exception as e:
            print(f"Bad payload: {e}", file=sys.stderr)

    client = mqtt.Client(
        client_id=f"{settings.mqtt_client_id_prefix}-sub-{unit_id}",
        protocol=mqtt.MQTTv311,
    )
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(settings.mqtt_host, settings.mqtt_port, keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    main()
