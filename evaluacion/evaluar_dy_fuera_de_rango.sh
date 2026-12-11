#!/bin/bash
# 9-dic: evalua un checkpoint con el rango de y (dy) del tomate cambiado TEMPORALMENTE en la linea 208 del cfg. Restaura al salir.
# Uso: bash ~/xarm6_lab/evaluacion/evaluar_dy_fuera_de_rango.sh <etiqueta> <corrida/model_N.pt> <ymin_cm> <ymax_cm> <base_semilla>
# Ej:  bash ~/xarm6_lab/evaluacion/evaluar_dy_fuera_de_rango.sh ppo600_imitA_dy7a8 2026-12-09_08-30-10/model_9997.pt -7 8 3000
ETQ=${1:?Falta la etiqueta}; MOD=${2:?Falta corrida/model_N.pt}; YMIN=${3:?Falta ymin en cm}; YMAX=${4:?Falta ymax en cm}; BASE=${5:?Falta la base de semilla}
LAB=~/xarm6_lab
CFG=$LAB/xarm6_tasks/lift_pinza3_cfg.py
BK=$CFG.pre_rango_dy_$(date +%H%M%S)
ORIG='"y": (-0.04, 0.05)'
if [ "$(sed -n 208p $CFG | grep -c -F "$ORIG")" != "1" ]; then echo "La linea 208 no contiene $ORIG (cfg ya modificado?): abortado"; sed -n 208p $CFG; exit 1; fi
cp "$CFG" "$BK" || exit 1
trap 'cp "$BK" "$CFG"; echo "cfg restaurado desde $BK:"; sed -n 208p "$CFG"' EXIT
YMIN_M=$(awk -v v="$YMIN" 'BEGIN{printf "%.4f", v/100}')
YMAX_M=$(awk -v v="$YMAX" 'BEGIN{printf "%.4f", v/100}')
sed -i "208s/\"y\": (-0.04, 0.05)/\"y\": ($YMIN_M, $YMAX_M)/" "$CFG"
echo "linea 208 ahora:"; sed -n 208p "$CFG"
bash $LAB/evaluacion/evaluar_modelo_suelto_semilla.sh "$ETQ" "$MOD" "$BASE"
