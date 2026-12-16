#!/bin/bash
# Uso: bash ~/xarm6_lab/herramientas/estados/generar_estados.sh <corrida/model_N.pt> [semilla_base=5000] [opciones extra]
# Guarda estados reales de traspaso (politica 1 -> 2) con alturas y anillo completo. Escribe en ~/xarm6_lab/estados_traspaso/.
MODELO="$1"
SEMILLA="${2:-5000}"
if [ -z "$MODELO" ]; then echo "falta <corrida/model_N.pt>"; exit 1; fi
cd ~/IsaacLab
XARM_ALTURAS=1 XARM_ANILLO="0.376,0.65,-85,85" PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/herramientas/estados/generar_estados_traspaso.py --headless --modelos "$MODELO" --semilla_base "$SEMILLA" "${@:3}" 2>&1 | grep -E "^\[G\]|Error|Traceback|assert"
