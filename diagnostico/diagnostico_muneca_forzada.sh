#!/bin/bash
# Politica actual con joint4/joint6 forzados a accion 0. Uso: bash ~/xarm6_lab/diagnostico/diagnostico_muneca_forzada.sh [--politica RUTA] [--pasos N]
cd ~/IsaacLab || exit 1
PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/xarm6_lab systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/diagnostico/diagnostico_muneca_forzada.py --headless "$@" 2>&1 | grep -E "\[F\]|Error|Traceback|File \""
