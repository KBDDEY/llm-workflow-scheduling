"""Resolve the GPU configuration and input dataset for a suite run."""

from __future__ import annotations

import tomllib
from pathlib import Path

from . import config as cfg


SUITE_CONFIG_PATH = Path(__file__).with_name("suite.toml")


def load_suite_config() -> tuple[list[str], Path]:
    """Load devices and the fixed dataset path."""
    try:
        with SUITE_CONFIG_PATH.open("rb") as source:
            overrides = tomllib.load(source)
    except FileNotFoundError:
        overrides = {}
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {SUITE_CONFIG_PATH}: {exc}") from exc

    unknown = overrides.keys() - {"devices", "dataset"}
    if unknown:
        raise ValueError(f"Unknown keys in {SUITE_CONFIG_PATH.name}: {', '.join(sorted(unknown))}")

    devices = overrides.get("devices", cfg.DEVICES)
    if not isinstance(devices, list) or any(
        not isinstance(device, str) or not device.strip() for device in devices
    ):
        raise ValueError("Suite devices must be a list of non-empty GPU names")

    dataset = overrides.get("dataset", "datasets/dataset.json")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("Suite dataset must be a non-empty file path")
    return list(devices), SUITE_CONFIG_PATH.parent / dataset
