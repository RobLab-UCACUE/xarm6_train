#!/bin/bash
# Giro de muneca por fase con la politica exportada. Uso: bash ~/xarm6_lab/diagnostico/diagnostico_muneca.sh [--politica RUTA] [--pasos N]
cd ~/IsaacLab || exit 1
PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/xarm6_lab systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/diagnostico/diagnostico_muneca.py --headless "$@" 2>&1 | grep -E "\[M\]|Error|Traceback|File \""
