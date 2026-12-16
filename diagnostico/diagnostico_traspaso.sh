#!/bin/bash
# Uso: bash ~/xarm6_lab/diagnostico/diagnostico_traspaso.sh <corrida/model_N.pt> [semilla_base=3000]
# Mide el traspaso (politica 1 -> 2) con alturas y anillo completo. Solo lectura.
MODELO="$1"
SEMILLA="${2:-3000}"
if [ -z "$MODELO" ]; then echo "falta <corrida/model_N.pt>"; exit 1; fi
cd ~/IsaacLab
XARM_ALTURAS=1 XARM_ANILLO="0.376,0.65,-85,85" PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/diagnostico/diagnostico_traspaso.py --headless --modelos "$MODELO" --semilla_base "$SEMILLA" "${@:3}" 2>&1 | grep -E "^\[H\]"
