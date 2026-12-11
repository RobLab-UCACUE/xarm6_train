#!/bin/bash
# Ver en Newton la politica guardada en una iteracion (y exportarla a <corrida>/exported/policy.pt).
# Uso: bash ~/xarm6_lab/visualizar_iteracion_newton.sh [carpeta_corrida] [model_N.pt]
#      sin carpeta -> la corrida mas reciente; sin modelo -> su ultimo checkpoint
BASE=~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate
CARPETA=${1:-$(ls -t "$BASE" | head -n 1)}
MODELO=${2:-$(ls -1v "$BASE/$CARPETA" | grep '^model_.*\.pt$' | tail -n 1)}
echo "== visualizando: $CARPETA / $MODELO (cerrar con la ventana de Newton) =="
cd ~/IsaacLab || exit 1
PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/xarm6_lab systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Xarm6-Pinza3-Tomate-v0 \
  --external_callback xarm6_tasks.registro.registrar --num_envs 4 \
  --checkpoint "$BASE/$CARPETA/$MODELO" --viz newton
