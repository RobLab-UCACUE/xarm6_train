#!/bin/bash
# Politica actual con joint6 inicial distinto. Uso: bash ~/xarm6_lab/diagnostico/diagnostico_yaw_inicial.sh [--offsets -40 0 40] [--politica RUTA]
cd ~/IsaacLab || exit 1
PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/xarm6_lab systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/diagnostico/diagnostico_yaw_inicial.py --headless "$@" 2>&1 | grep -E "\[O\]|Error|Traceback|File \""
