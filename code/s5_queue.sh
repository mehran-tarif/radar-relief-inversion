#!/bin/bash
# S5 part A on the ASUS: waits until the queue of idea 10 has ended and the card was free twice, 90 s apart. Touches nothing outside ~/idea09.
cd ~/idea09/code
free_card() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
queue() { pgrep -f "code/run_ns_asus[.]sh" > /dev/null; }
while true; do
  if ! queue && free_card; then sleep 90; if ! queue && free_card; then break; fi; fi
  sleep 60
done
echo "start $(date '+%F %T')"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH=$HOME/idea09/lib
/home/mehran/rat1/fdborder/.venv/bin/python -u -W ignore s5.py .. unet_train --device cuda
echo "exit $? $(date '+%F %T')"
