#!/bin/bash
# 2-dic: barrido del umbral de inclinacion de la regla de cierre (opcion C) con checkpoints fijos, sin entrenar.
# Uso: bash ~/xarm6_lab/evaluacion/barrido_umbral_cierre.sh "<umbral1> <umbral2> ..." <corrida/model_N.pt> [<corrida/model_N.pt> ...]
# Al terminar (o si algo falla) deja el umbral en el valor que tenia al empezar.
LAB=~/xarm6_lab
CFG=$LAB/xarm6_tasks/lift_pinza3_cfg.py
SAL=$LAB/resultados/salida_barrido_umbral_cierre.txt
ORIG=$(grep -o "auto_incl_max_deg=[0-9.]*" "$CFG" | head -1 | cut -d= -f2)
if [ -z "$ORIG" ]; then echo "No se encontro auto_incl_max_deg en $CFG: abortado"; exit 1; fi
if [ $# -lt 2 ]; then echo "Uso: bash barrido_umbral_cierre.sh \"12 10 8\" <corrida/model_N.pt> ..."; exit 1; fi
UMBRALES="$1"
shift
trap 'python3 $LAB/evaluacion/aplicar_cierre_con_inclinacion.py "$ORIG" > /dev/null; echo "umbral restaurado a $ORIG"' EXIT
echo "=== barrido $(date +%F_%T) umbral original $ORIG ===" | tee -a "$SAL"
for U in $UMBRALES; do
  python3 $LAB/evaluacion/aplicar_cierre_con_inclinacion.py "$U" | tail -1
  PYTHONPATH=$LAB ~/IsaacLab/isaaclab.sh -p $LAB/diagnostico/diagnostico_inclinacion_absoluta.py --headless --modelos "$@" 2>&1 \
    | grep -E "^\[I\] (===|todos)" | sed "s/^\[I\]/[U=$U]/" | tee -a "$SAL"
done
echo "=== fin barrido ===" | tee -a "$SAL"
