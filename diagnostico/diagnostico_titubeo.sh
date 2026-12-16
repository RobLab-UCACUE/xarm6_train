#!/bin/bash
# Uso: bash ~/xarm6_lab/diagnostico/diagnostico_titubeo.sh <corrida> <N1> [<N2> ...]     (ej.: diagnostico_titubeo.sh 2026-12-16_12-29-22 15700 16500 17687)
# Mide el titubeo de cada checkpoint model_<N>.pt de la corrida. Por defecto XARM_SIN_L3=1 (se puede pasar otro valor por delante).
if [ $# -lt 2 ]; then echo "falta <corrida> y al menos un <N>"; exit 1; fi
CORRIDA="$1"
shift
MODELOS=()
for N in "$@"; do MODELOS+=("$CORRIDA/model_$N.pt"); done
export XARM_SIN_L3=${XARM_SIN_L3:-1}
echo "XARM_SIN_L3=$XARM_SIN_L3"
cd ~/IsaacLab
XARM_ALTURAS=1 XARM_ANILLO="0.376,0.65,-85,85" XARM_INVERSO_PROB=0 PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/diagnostico/diagnostico_titubeo.py --headless --modelos "${MODELOS[@]}" 2>&1 | grep -E "^\[Q|Error|Traceback|assert"
