#!/bin/bash
# 9-dic: como evaluar_modelo_suelto.sh pero con otra base de semilla de evaluacion (originales intactos, no pisa salidas).
# Uso: bash ~/xarm6_lab/evaluacion/evaluar_modelo_suelto_semilla.sh <etiqueta> <corrida/model_N.pt> <base_semilla>
# Semillas usadas: base y base+1 (--reps 2). No usar 1000/1001 (evaluaciones previas) ni 2000+ (datos de imitacion).
ETQ=${1:?Falta la etiqueta}
MOD=${2:?Falta corrida/model_N.pt}
BASE=${3:?Falta la base de semilla (p. ej. 3000)}
LAB=~/xarm6_lab
SAL=$LAB/resultados/salida_eval_${ETQ}.txt
if [ -e "$SAL" ]; then echo "Ya existe (no se sobrescribe): $SAL"; exit 1; fi
if [ ! -e ~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/$MOD ]; then echo "No existe el checkpoint: $MOD"; exit 1; fi
if [ "$BASE" = "1000" ]; then echo "La base 1000 es la de siempre: usa otra"; exit 1; fi
LISTA="diagnostico_costo_aumento_incl:K diagnostico_altura_rangos:R diagnostico_altura_levantamiento:A diagnostico_pareja:P diagnostico_cambio_con_signo:S diagnostico_empuje_tomate:M diagnostico_inclinacion_absoluta:I"
# copias temporales con la base cambiada (se borran al salir)
for S in $LISTA; do
  NOM=${S%%:*}
  sed "s/1000 + r/$BASE + r/" $LAB/diagnostico/$NOM.py > $LAB/tmp_${NOM}_s$BASE.py
  if ! grep -q "$BASE + r" $LAB/tmp_${NOM}_s$BASE.py; then echo "No se pudo cambiar la semilla en $NOM: abortado"; rm -f $LAB/tmp_*_s$BASE.py; exit 1; fi
done
trap 'rm -f $LAB/tmp_*_s$BASE.py' EXIT
cd ~/IsaacLab || exit 1
echo "=== evaluacion $ETQ ($MOD) semillas $BASE y $((BASE+1)) $(date +%F_%T) ===" | tee -a "$SAL"
echo "umbral de cierre en el cfg: $(grep -o 'auto_incl_max_deg=[0-9.]*' $LAB/xarm6_tasks/lift_pinza3_cfg.py | head -1)" | tee -a "$SAL"
for S in $LISTA; do
  NOM=${S%%:*}; TAG=${S##*:}
  PYTHONPATH=$LAB ./isaaclab.sh -p $LAB/tmp_${NOM}_s$BASE.py --headless --reps 2 --modelos "$MOD" 2>&1 \
    | grep -E "^\[$TAG\]|Error|Traceback" | tee -a "$SAL"
done
echo "=== fin $ETQ ===" | tee -a "$SAL"
