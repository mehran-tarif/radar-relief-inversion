#!/bin/bash
# S7 on the training laptop: waits until nothing of the other project runs and the card was free twice, 60 s apart. Stops nothing, touches nothing outside its own folder.
cd ~/idea09/code
free_card() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
queue() { pgrep -f "code/run_ns_asus[.]sh|idea10/cod[e]/" > /dev/null; }
while true; do
  if ! queue && free_card; then sleep 60; if ! queue && free_card; then break; fi; fi
  sleep 20
done
echo "start $(date '+%F %T')"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH=$HOME/idea09/lib
$HOME/rat1/fdborder/.venv/bin/python -u -W ignore s7_controls.py .. train --device cuda
echo "exit $? $(date '+%F %T')"
