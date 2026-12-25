#!/bin/bash
# run on the ASUS: bash go.sh time|train
cd ~/idea09/code && export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH=$HOME/idea09/lib
exec $HOME/rat1/fdborder/.venv/bin/python -u -W ignore s3.py .. "$1" --device cuda
