"""Entry: from helium_demo/benchmark with PYTHONPATH=../src:.

  python -m repo              # run config.TASK_QUEUE with the configured mode
  python -m repo --fifo-tail   # run config.TASK_QUEUE with FIFO and tail expansion
  python -m repo --dry-run    # dataset + strategy plan only (no vLLM)
  python -m repo --suite results/paper_run  # run the fixed queue dataset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _ensure_paths() -> None:
    # here:repo 
    here = Path(__file__).resolve().parent
    # benchmark_dir: helium_demo/benchmark
    benchmark_dir = here.parent
    # helium_demo: helium_demo
    helium_demo = benchmark_dir.parent
    # src: helium_demo/src
    src = helium_demo / "src"
    # add src and benchmark_dir to sys.path
    for path in (str(src), str(benchmark_dir)):
        if path not in sys.path:
            sys.path.insert(0, path) # insert at the beginning of the path


def main(argv: list[str] | None = None) -> None:
    _ensure_paths()
    parser = argparse.ArgumentParser(description="GPU scheduler; group selected in config.py")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Build dataset and print schedule plan without starting vLLM",
    )
    mode.add_argument(
        "--suite",
        type=Path,
        metavar="OUTPUT_DIR",
        help="Run a queue dataset under all four configurations into a new directory",
    )
    mode.add_argument(
        "--fifo-tail",
        action="store_true",
        help="Run the configured single queue with FIFO and tail expansion",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        metavar="QUEUES_JSON",
        help="Load a previously saved queue dataset for --suite",
    )
    args = parser.parse_args(argv)

    if args.suite is not None:
        from .suite import run_suite

        try:
            run_suite(args.suite, dataset_path=args.dataset)
        except (FileExistsError, ValueError) as exc:
            parser.error(str(exc))
        return
    if args.dataset is not None:
        parser.error("--dataset requires --suite")

    from . import config as cfg
    from .strategy import AllSingleCardStrategy

    fifo_tail = args.fifo_tail or cfg.RUN_FIFO_TAIL
    flavor = "helium_new2" if fifo_tail else cfg.RUN_FLAVOR
    if flavor not in ("helium2", "helium_new2"):
        parser.error("config.RUN_FLAVOR must be 'helium2' or 'helium_new2'")
    print(f"run flavor={flavor}", flush=True)
    strategy = AllSingleCardStrategy() if fifo_tail else None

    if args.dry_run:
        from .scheduler import dry_run_plan

        plan = (
            dry_run_plan(flavor=flavor, strategy=strategy)
            if strategy is not None
            else dry_run_plan(flavor=flavor)
        )
        for line in plan.lines():
            print(line, flush=True)
        return

    from .scheduler import run_experiment

    if strategy is not None:
        report = run_experiment(
            strategy=strategy,
            flavor=flavor,
            enable_tail_acceleration=True,
        )
    else:
        report = run_experiment(flavor=flavor)
    for line in report.lines():
        print(line, flush=True)
    print(f"wrote {cfg.RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
