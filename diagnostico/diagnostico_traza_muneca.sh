#!/bin/bash
# Traza de joint6 y vecinas con la politica actual. Uso: bash ~/xarm6_lab/diagnostico/diagnostico_traza_muneca.sh [--politica RUTA] [--cada N]
cd ~/IsaacLab || exit 1
PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/xarm6_lab systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/diagnostico/diagnostico_traza_muneca.py --headless "$@" 2>&1 | grep -E "\[T\]|Error|Traceback|File \""
