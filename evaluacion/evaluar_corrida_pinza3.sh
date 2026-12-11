#!/bin/bash
# Uso: bash ~/xarm6_lab/evaluacion/evaluar_corrida_pinza3.sh <carpeta_corrida> <model_N.pt> [<model_N.pt> ...]
# Tabla de entrenamiento (+ aumento_incl y muneca_*) y diagnosticos [K], [R], [A] sobre los checkpoints dados.
set -u
CARPETA=${1:?Falta la carpeta de la corrida}
shift
BASE=~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate
cd ~/IsaacLab || exit 1
bash ~/xarm6_lab/tabla_resultados_entrenamiento.sh "$CARPETA" 50
echo "--- columnas extra (costo nuevo y muneca) ---"
python3 - "$BASE/$CARPETA/tabla_cada50.csv" "aumento_incl muneca_camino muneca_golpe muneca_carga muneca_ascenso" << 'PY' | column -t
import csv, sys
ex = sys.argv[2].split()
r = list(csv.DictReader(open(sys.argv[1])))
ks = [k for k in r[0] if k.split('/')[-1] in ex]
print('it', *[k.split('/')[-1] for k in ks])
for x in r:
    print(x['it'], *[x[k] for k in ks])
PY
MODELOS=()
for m in "$@"; do MODELOS+=("$CARPETA/$m"); done
for S in diagnostico_costo_aumento_incl:K diagnostico_altura_rangos:R diagnostico_altura_levantamiento:A; do
  NOM=${S%%:*}; TAG=${S##*:}
  PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/diagnostico/$NOM.py --headless --reps 2 --modelos "${MODELOS[@]}" 2>&1 \
    | grep -E "^\[$TAG\]|Error|Traceback|error" | tee ~/xarm6_lab/resultados/salida_${NOM}_$CARPETA.txt
done
