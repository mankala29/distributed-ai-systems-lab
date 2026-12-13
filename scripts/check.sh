#!/bin/sh
# All checks. Installs nothing.
set -eu
cd "$(dirname "$0")/.."

# Globally installed pytest plugins must not affect this project.
cd python
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
