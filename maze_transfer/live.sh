#!/usr/bin/env bash
set -eu
# Read only. This pane can be detached without affecting the GPU queue.
while true; do
    clear
    date -u '+%F %T UTC'
    .venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('transfer_runs')
q=json.loads((p/'queue_state.json').read_text())
print('Queue',q['status'],'stage',q.get('stage'),'method',q.get('method'),'seed',q.get('seed'))
if 'method' in q:
    d=p/'training'/q['method']/f"seed_{q['seed']}"/'progress.json'
    if d.exists():
        e=json.loads(d.read_text())
        print('Update',e['step'],'/',e['target'],'latest validation checkpoint',e['best_step'])
print('Verified job markers',len(list((p/'jobs').glob('*.json'))))
d=p/'delivery/STATUS.json'
if d.exists():
    x=json.loads(d.read_text())
    print('Verified evaluation cells',x['verified_main_evaluations'],'/',x['expected_main_evaluations'],'archived',x['archived_main_evaluations'])
PY
    tail -6 transfer_runs/queue.log
    sleep 10
done
