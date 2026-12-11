#!/bin/bash
# Tabla alineada de una corrida RSL-RL de Xarm6-Pinza3-Tomate.
# Uso: bash ~/xarm6_lab/tabla_resultados_entrenamiento.sh [carpeta_corrida] [cada_N_iteraciones]
#      sin carpeta -> la corrida mas reciente; sin N -> 100
BASE=~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate
CARPETA=${1:-$(ls -t "$BASE" | head -n 1)}
CADA=${2:-100}
R="$BASE/$CARPETA"
EXTRA="mean_std muneca_camino muneca_rampa muneca_golpe golpe_rampa muneca_carga carga_rampa muneca_ascenso ascenso_rampa muneca_joint5 giro_muneca joint_vel action_rate pre_agarre cierre_lejos"
echo "== corrida: $CARPETA (cada $CADA it) =="
cd ~/IsaacLab || exit 1
./isaaclab.sh -p ~/xarm6_lab/tabla_tensorboard.py "$R" "$CADA" 2>&1 | grep -vE "WARNING|INFO|CSV" | column -t
python3 -c "import csv,sys; ex=sys.argv[2].split(); r=list(csv.DictReader(open(sys.argv[1]))); ks=[k for k in r[0] if k.split('/')[-1] in ex]; print('it',*[k.split('/')[-1] for k in ks]); [print(x['it'],*[x[k] for k in ks]) for x in r]" "$R/tabla_cada$CADA.csv" "$EXTRA" | column -t
