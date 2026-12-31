# Adaptive Multi-GPU Scheduling for LLM Workflows

Implementation accompanying *Adaptive Multi-GPU Scheduling for LLM Workflows in Batch Environments with Exclusive Resource Allocation*. The graph execution layer and workflow definitions are based on the [Helium project](https://github.com/kaiitunnz/helium). The original license is included in `LICENSE`.

## Installation

The experiments use Linux, Python 3.11, NVIDIA GPUs, and Qwen2.5-3B-Instruct. Install [uv](https://docs.astral.sh/uv/) and run the following command from the repository root:

```bash
bash scripts/install_all.sh
```

The script installs the runtime Python dependencies, the `helium-v0.16.0` version of vLLM, and LMCache v0.3.5. Set `HELIUM_MODEL_PATH` to a local copy of the model if it is already downloaded:

```bash
export HELIUM_MODEL_PATH=/path/to/Qwen2.5-3B-Instruct
```

The model ID `Qwen/Qwen2.5-3B-Instruct` is the default. The Amazon Reviews'23 and TAT-QA input data are downloaded by the corresponding dataset loaders when needed.

## Queue scheduling experiments

From the repository root:

```bash
cd benchmark
PYTHONPATH=../src:. ../.venv/bin/python -m repo --suite results/paper_run
```

This runs the fixed 20-queue dataset in `repo/datasets/dataset.json` under the four configurations. GPU devices and the dataset path are set in `repo/suite.toml`. Use a new output directory for each run.

To run an individual queue, set `TASK_QUEUE`, `DEVICES`, and the policy options in `repo/config.py` and run:

```bash
PYTHONPATH=../src:. ../.venv/bin/python -m repo
```

The `--dry-run` option prints the initial scheduling plan without starting inference engines.

## Single-workflow measurements

From the repository root, choose the same `HELIUM_SAMPLE_INDEX` for each GPU configuration. Indices are zero-based positions in the dataset loaders. The scripts in `benchmark/newResearch` measure graph execution time after engine startup. For example:

```bash
export PYTHONPATH=src:benchmark
export HELIUM_SAMPLE_INDEX=0
export HELIUM_CONTROL_DEVICE=cuda:0
export HELIUM_EXPERIMENT_DEVICES=cuda:0,cuda:1
.venv/bin/python benchmark/newResearch/run_ref_parallel_control_2.py
.venv/bin/python benchmark/newResearch/run_ref_parallel_experiment_2.py
```

The corresponding `run_ref_iterative_amazon_*_2.py` and `run_ref_debate_tatqa_*_2.py` scripts run the I and D workflows. The GPU lists can be changed to repeat measurements at different replica counts. Run these scripts sequentially.
