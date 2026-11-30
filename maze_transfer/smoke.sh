#!/usr/bin/env bash
set -euo pipefail
export TRANSPORT_OUTPUT_ROOT=transfer_runs/smoke TRANSPORT_DEDICATED_GPU=1
p=.venv/bin/python
mkdir -p "$TRANSPORT_OUTPUT_ROOT"
stock=configs/cpu_smoke_maze.json
$p -m transport_reasoning prepare-data --config "$stock" > "$TRANSPORT_OUTPUT_ROOT/prepare.json"
$p -m transport_reasoning train --config "$stock" > "$TRANSPORT_OUTPUT_ROOT/train.json"
ck=$($p -c 'from transport_reasoning.config import load;print(load("configs/cpu_smoke_maze.json").run_dir()/"checkpoint_best.pt")')
$p -m transport_reasoning evaluate --config "$stock" --checkpoint "$ck" --split test > "$TRANSPORT_OUTPUT_ROOT/test.json"
$p - <<'PY'
import json
from pathlib import Path
p=Path('transfer_runs/smoke');c=json.loads(Path('configs/cpu_smoke_maze.json').read_text())
c.update(device='cuda')
(p/'cuda.json').write_text(json.dumps(c))
PY
cfg=$TRANSPORT_OUTPUT_ROOT/cuda.json
$p -m transport_reasoning train --config "$cfg" > "$TRANSPORT_OUTPUT_ROOT/cuda_train.json"
ck=$($p -c 'from transport_reasoning.config import load;print(load("transfer_runs/smoke/cuda.json").run_dir()/"checkpoint_best.pt")')
$p -m transport_reasoning evaluate --config "$cfg" --checkpoint "$ck" --split validation > "$TRANSPORT_OUTPUT_ROOT/cuda_validation.json"
