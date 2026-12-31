#!/bin/bash
set -eo pipefail

cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
    uv venv .venv --python 3.11
fi
source .venv/bin/activate

uv pip install -r requirements.txt
bash scripts/install_vllm.sh
bash scripts/install_lmcache.sh

if [ ! -f .env ]; then
    cp .env.template .env
fi
