#!/usr/bin/env bash
# S1 environment and downloads, Mac or Linux.
#   bash s1_setup.sh ROOT      Mac: ROOT = the 09_SAR_relief folder.  ASUS: ROOT = ~/idea09
# Everything stays in ROOT (.venv, hf, data), except the shared package cache of pip or uv.
set -euo pipefail
R="${1:?give ROOT}"
mkdir -p "$R/data/S1_work" "$R/logs" "$R/hf"
cd "$R"
export HF_HOME="$PWD/hf"
PKG="torch==2.16.0 torchvision==0.29.2 terratorch==1.2.17 numcodecs scipy pandas pyarrow"
UV="$(command -v uv || true)"; [ -z "$UV" ] && [ -x ~/.local/bin/uv ] && UV=~/.local/bin/uv
if [ -n "$UV" ]; then
  [ -d .venv ] || "$UV" venv --python 3.12 .venv
  "$UV" pip install -q --python .venv/bin/python $PKG
  "$UV" pip freeze --python .venv/bin/python > "logs/env_freeze_$(uname -s).txt"
else
  [ -d .venv ] || python3.12 -m venv .venv
  .venv/bin/python -m pip install -q $PKG
  .venv/bin/python -m pip freeze > "logs/env_freeze_$(uname -s).txt"
fi

HF=.venv/bin/hf
$HF download ibm-esa-geospatial/TerraMind-1.0-base TerraMind_v1_base.pt --revision fb96c70d0a5f68dcc44030b89cbfd8ec3fb0c67a
$HF download ibm-esa-geospatial/TerraMind-1.0-Tokenizer-DEM TerraMind_Tokenizer_DEM.pt --revision aba0a5650a19eb82283e52ce59320c38c41f1e56
$HF download ibm-esa-geospatial/TerraMesh --repo-type dataset --revision ada84038b9d383d44e62fd2ee71a7535e112489e \
  --include "val/S1GRD/ssl4eos12_*" --include "val/DEM/ssl4eos12_*" --include "val_metadata.parquet" --local-dir data/TerraMesh --max-workers 4

# The weights must be the published files.
if command -v shasum > /dev/null; then SUM="shasum -a 256"; else SUM="sha256sum"; fi
S=hf/hub
echo "83c3a0938067c83867a46e564443c2fa38383bf4f966d931b11cb025b847d7ec  $(ls $S/models--ibm-esa-geospatial--TerraMind-1.0-base/snapshots/*/TerraMind_v1_base.pt)" | $SUM -c
echo "3d25bdf589391b6d15bb54177af7894c0d19a056e345500334f8db63dff1471b  $(ls $S/models--ibm-esa-geospatial--TerraMind-1.0-Tokenizer-DEM/snapshots/*/TerraMind_Tokenizer_DEM.pt)" | $SUM -c
ls data/TerraMesh/val/S1GRD | wc -l
ls data/TerraMesh/val/DEM | wc -l
du -sh .venv hf data
echo SETUP_DONE
