"""
Export a small 3-layer 1D-CNN to INT8 TFLite for Tier 1 (teacher-student placeholder).

Run from repo root:  python -m models.build_dummy_sentry_model

Input shape: (1, 30, 21). Output: single RUL scalar (float semantics; values uncalibrated).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


def build_model() -> tf.keras.Model:
    inputs = tf.keras.layers.Input(shape=(30, 21), name="sensor_window")
    x = tf.keras.layers.Conv1D(16, 3, padding="same", activation="relu", name="conv1")(inputs)
    x = tf.keras.layers.Conv1D(8, 3, padding="same", activation="relu", name="conv2")(x)
    x = tf.keras.layers.Conv1D(4, 3, padding="same", activation="relu", name="conv3")(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name="gap")(x)
    out = tf.keras.layers.Dense(1, name="rul")(x)
    return tf.keras.Model(inputs, out, name="eams_sentry_1dcnn")


def representative_data_gen():
    rng = np.random.default_rng(42)
    for _ in range(300):
        yield [rng.random((1, 30, 21), dtype=np.float32)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "sentry_model.tflite",
    )
    parser.add_argument("--float-only", action="store_true", help="Skip full INT8 (dynamic quant only)")
    args = parser.parse_args()

    model = build_model()
    model.summary()

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if not args.float_only:
        converter.representative_dataset = representative_data_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    args.out.write_bytes(tflite_model)
    print(f"Wrote {args.out} ({len(tflite_model)} bytes)")


if __name__ == "__main__":
    main()
