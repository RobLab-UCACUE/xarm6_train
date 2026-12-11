#!/bin/bash
# Posiciones vs joint_vel de joint4/joint6. Uso: bash ~/xarm6_lab/diagnostico/diagnostico_velocidad_muneca.sh [--politica RUTA] [--sigma 0.025]
cd ~/IsaacLab || exit 1
PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/xarm6_lab systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/diagnostico/diagnostico_velocidad_muneca.py --headless "$@" 2>&1 | grep -E "\[V\]|Error|Traceback|File \""
