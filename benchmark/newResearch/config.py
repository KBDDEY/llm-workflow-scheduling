"""Settings shared by the single-workflow measurement scripts."""

import os


MODEL = os.environ.get("HELIUM_MODEL_PATH", "Qwen/Qwen2.5-3B-Instruct")
SAMPLE_INDEX = int(os.environ.get("HELIUM_SAMPLE_INDEX", "0"))
DEVICE = os.environ.get("HELIUM_CONTROL_DEVICE", "cuda:0")
DEVICES = [
    device.strip()
    for device in os.environ.get("HELIUM_EXPERIMENT_DEVICES", "cuda:0,cuda:1").split(",")
]

if SAMPLE_INDEX < 0:
    raise ValueError("HELIUM_SAMPLE_INDEX must be non-negative")
if not DEVICE.strip() or not all(DEVICES) or len(set(DEVICES)) != len(DEVICES):
    raise ValueError("Configure distinct, non-empty GPU device names")
