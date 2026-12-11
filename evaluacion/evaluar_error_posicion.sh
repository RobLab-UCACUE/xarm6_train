#!/bin/bash
# 9-dic: evalua un checkpoint con error de posicion del tomate en las observaciones (solo en este proceso).
# Uso: bash ~/xarm6_lab/evaluacion/evaluar_error_posicion.sh <etiqueta> <corrida/model_N.pt> <vibracion_cm> <desfase_cm> <base_semilla>
ETQ=${1:?Falta la etiqueta}; MOD=${2:?Falta corrida/model_N.pt}; VIB=${3:?Falta vibracion en cm}; BIAS=${4:?Falta desfase en cm}; BASE=${5:?Falta la base de semilla}
export XARM_ERR_VIB_CM=$VIB
export XARM_ERR_BIAS_CM=$BIAS
echo "error de posicion del tomate: vibracion sigma $VIB cm, desfase sigma $BIAS cm (por eje)"
bash ~/xarm6_lab/evaluacion/evaluar_modelo_suelto_semilla.sh "$ETQ" "$MOD" "$BASE"
echo "error de posicion usado: vibracion sigma $VIB cm, desfase sigma $BIAS cm (por eje)" >> ~/xarm6_lab/resultados/salida_eval_${ETQ}.txt
