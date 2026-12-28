#!/bin/bash
set -eu
source "$(dirname "$0")/env28.sh" "$1"
exec 7>>"$LOGS/locks/$LANE.agent"
flock -n 7 || exit 75
exec >>"$LOGS/logs/$LANE.agent.log" 2>&1
echo "$(date -Is) started $LANE on $(hostname) $DIST_UUID"
(cd "$LINKS" && sha256sum --quiet -c ready.sha256)
idle(){
  local pidlist used
  pidlist="$(nvidia-smi -i "$DIST_UUID" --query-compute-apps=pid --format=csv,noheader)" || return 1
  used="$(nvidia-smi -i "$DIST_UUID" --query-gpu=memory.used --format=csv,noheader,nounits)" || return 1
  [[ -z "$pidlist" && "$used" -lt 100 ]]
}
if [[ "$LANE" != main && ! -f "$LOGS/done/first.$LANE" ]]; then
  for i in 1 2; do
    if ! idle; then echo "$(date -Is) device busy. No work launched"; break; fi
    if "$PY" -Bu "$DIST/first.py"; then
      date -Is > "$LOGS/done/first.$LANE"; break
    fi
    echo "$(date -Is) bootstrap failed, attempt $i"
    sleep 25
  done
fi
echo "$(date -Is) waiting for queue"
while [[ ! -f "$DIST/live.sha256" ]]; do sleep 10; done
while [[ ! -f "$LOGS/FINISHED.json" && ! -f "$LOGS/PAUSE.$LANE" ]]; do
  if (cd "$DIST" && sha256sum --quiet -c live.sha256) && "$PY" -Bu "$DIST/agent.py"; then break; fi
  echo "$(date -Is) supervisor retry"
  sleep 40
done
echo "$(date -Is) worker exit"
