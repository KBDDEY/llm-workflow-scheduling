#!/bin/bash
# Fetch LMCache submodule and install it in editable mode
#
# Usage:
#   bash scripts/install_lmcache.sh

set -eo pipefail

git submodule update --init -- src/LMCache
cd src/LMCache
uv pip install -r requirements/build.txt
uv pip install -e . --no-build-isolation
cd -
