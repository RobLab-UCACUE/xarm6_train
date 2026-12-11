#!/bin/bash
# 8-dic: evalua UN checkpoint sin entrenar con las herramientas de siempre y NO pisa salidas anteriores.
# Uso: bash ~/xarm6_lab/evaluacion/evaluar_modelo_suelto.sh <etiqueta> <corrida/model_N.pt>
ETQ=${1:?Falta la etiqueta (p. ej. imitA_r1)}
MOD=${2:?Falta corrida/model_N.pt}
LAB=~/xarm6_lab
SAL=$LAB/resultados/salida_eval_${ETQ}.txt
if [ -e "$SAL" ]; then echo "Ya existe (no se sobrescribe): $SAL"; exit 1; fi
if [ ! -e ~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/$MOD ]; then echo "No existe el checkpoint: $MOD"; exit 1; fi
cd ~/IsaacLab || exit 1
echo "=== evaluacion $ETQ ($MOD) $(date +%F_%T) ===" | tee -a "$SAL"
for S in diagnostico_costo_aumento_incl:K diagnostico_altura_rangos:R diagnostico_altura_levantamiento:A diagnostico_pareja:P diagnostico_cambio_con_signo:S diagnostico_empuje_tomate:M; do
  NOM=${S%%:*}; TAG=${S##*:}
  PYTHONPATH=$LAB ./isaaclab.sh -p $LAB/diagnostico/$NOM.py --headless --reps 2 --modelos "$MOD" 2>&1 \
    | grep -E "^\[$TAG\]|Error|Traceback" | tee -a "$SAL"
done
echo "--- [I] barrido de umbral de cierre 0 y 8 ---" | tee -a "$SAL"
bash $LAB/evaluacion/barrido_umbral_cierre.sh "0 8" "$MOD" 2>&1 | grep -E "U=|Error|Traceback|restaurado" | tee -a "$SAL"
echo "=== fin $ETQ ===" | tee -a "$SAL"
