"""Run a fixed queue dataset under the four experiment settings."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import NotRequired, TypedDict

from .dataset import build_fixed_dataset, validate_task_queue
from .runner import Flavor
from .scheduler import dry_run_plan, run_experiment
from .strategy import AllSingleCardStrategy
from .suite_config import load_suite_config


TOTAL_CARDS = 4


class QueueEntry(TypedDict):
    queue_id: str
    group: str
    tasks: list[tuple[str, int]]


class QueueManifest(TypedDict):
    total_cards: int
    queues: list[QueueEntry]
    seed: NotRequired[int]


_CASES: tuple[tuple[str, Flavor, bool, type[AllSingleCardStrategy] | None], ...] = (
    ("fifo", "helium2", False, None),
    ("adaptive", "helium_new2", False, None),
    ("fifo_tail", "helium_new2", True, AllSingleCardStrategy),
    ("adaptive_tail", "helium_new2", True, None),
)
_TYPE_SYMBOLS = {"iterative": "I", "debate": "D", "parallel": "P"}


def load_queue_dataset(path: Path | str) -> QueueManifest:
    """Read and validate a saved queue manifest, preserving order and repeats."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read queue dataset {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"{path}: queue dataset must be a JSON object")
    seed = data.get("seed")
    if "seed" in data and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"{path}: dataset seed must be an integer")
    total_cards = data.get("total_cards")
    if not isinstance(total_cards, int) or total_cards != TOTAL_CARDS:
        raise ValueError(f"{path}: queue dataset requires total_cards={TOTAL_CARDS}")
    entries = data.get("queues")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: queues must be a non-empty list")

    queues: list[QueueEntry] = []
    seen_ids: set[str] = set()
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: queues[{position}] must be an object")
        queue_id = entry.get("queue_id")
        if not isinstance(queue_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", queue_id
        ):
            raise ValueError(f"{path}: invalid queue_id at queues[{position}]")
        if queue_id.casefold() in seen_ids:
            raise ValueError(f"{path}: duplicate queue_id {queue_id!r}")
        seen_ids.add(queue_id.casefold())
        group = entry.get("group")
        if not isinstance(group, str):
            raise ValueError(f"{path}: {queue_id} group must be a string")
        samples = entry.get("tasks")
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"{path}: {queue_id} tasks must be a non-empty list")
        try:
            tasks: list[tuple[str, int]] = list(validate_task_queue(samples))
        except ValueError as exc:
            raise ValueError(f"{path}: {queue_id}: {exc}") from exc
        queues.append({"queue_id": queue_id, "group": group, "tasks": tasks})

    manifest: QueueManifest = {"total_cards": total_cards, "queues": queues}
    if seed is not None:
        manifest["seed"] = seed
    return manifest


def run_suite(
    output_dir: Path,
    *,
    dataset_path: Path | str | None = None,
) -> Path:
    """Run the saved queue dataset and record the four sets of results."""
    devices, configured_dataset = load_suite_config()
    if len(devices) != TOTAL_CARDS or len(set(devices)) != TOTAL_CARDS:
        raise ValueError(
            f"--suite requires {TOTAL_CARDS} distinct GPUs. "
            f"Set devices in suite.toml or DEVICES in config.py; got {devices!r}"
        )
    source = dataset_path if dataset_path is not None else configured_dataset
    manifest = load_queue_dataset(source)

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "queues.json").write_text(
        json.dumps({**manifest, "devices": devices}, indent=2) + "\n", encoding="utf-8"
    )
    summary_path = output_dir / "clearance.txt"

    with summary_path.open("w", encoding="utf-8") as summary:
        for entry in manifest["queues"]:
            queue_id = entry["queue_id"]
            samples = entry["tasks"]
            try:
                tasks = build_fixed_dataset(samples)
            except Exception as exc:
                raise RuntimeError(f"{queue_id}: failed to build the task inputs") from exc

            plan = dry_run_plan(devices=devices, tasks=tasks, flavor="helium_new2")
            branch = plan.adaptive_branch
            if branch is None:
                raise RuntimeError(f"{queue_id}: adaptive branch was not selected")
            order = " -> ".join(f"{_TYPE_SYMBOLS[label]}[{index}]" for label, index in samples)
            header = f"{branch} {queue_id}  {order}"
            print(header, flush=True)
            print(header, file=summary, flush=True)

            for name, flavor, tail_enabled, strategy_type in _CASES:
                print(f"  running {name}", flush=True)
                try:
                    report = run_experiment(
                        strategy=strategy_type() if strategy_type is not None else None,
                        devices=devices,
                        flavor=flavor,
                        result_path=output_dir / queue_id / f"{name}.txt",
                        tasks=tasks,
                        enable_tail_acceleration=tail_enabled,
                    )
                except Exception as exc:
                    raise RuntimeError(f"{queue_id}: {name} run failed") from exc

                result_line = f"  {name}: {report.clearance_seconds:.2f} s"
                print(result_line, flush=True)
                print(result_line, file=summary, flush=True)
            print(file=summary, flush=True)

    print(f"wrote {summary_path}", flush=True)
    return summary_path
