#!/usr/bin/env bash
# Create the isolated environment and fetch the pinned upstream code (idempotent).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "install uv (https://docs.astral.sh/uv/) or adapt to python -m venv + pip"; exit 1; }
[ -d .venv ] || uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple -r requirements.lock.txt
if [ ! -d third_party/dpm-solver ]; then
  git clone https://github.com/LuChengTHU/dpm-solver.git third_party/dpm-solver
fi
git -C third_party/dpm-solver checkout -q 52bc3fbcd5de56d60917b826b15d2b69460fc2fa
git -C third_party/dpm-solver rev-parse HEAD
mkdir -p third_party/dpm_solver_v1_8575f52 && git -C third_party/dpm-solver show 8575f52:dpm_solver_pytorch.py > third_party/dpm_solver_v1_8575f52/dpm_solver_v1.py
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
