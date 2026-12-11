#!/bin/bash
# Igual que entrenar.sh pero con semilla explicita (entrenar.sh usa la 42 por defecto).
# Uso:   bash ~/xarm6_lab/entrenar_semilla.sh <semilla> <iteraciones> [carpeta_a_reanudar model_N.pt]
# Nota:  al reanudar, <iteraciones> son ADICIONALES. La semilla cambia el muestreo y el entorno, no los pesos del checkpoint.
set -u
SEMILLA=${1:?Falta la semilla}
ITER=${2:?Falta el numero de iteraciones}
cd ~/IsaacLab || exit 1
powerprofilesctl set performance
echo "RAM usada antes: $(free -m | awk '/Mem:/{print $3}') MiB"
T=$(date +%H%M%S)
mkdir -p ~/xarm6_lab/logs
( while true; do
   echo "$(date +%T) ram=$(free -m | awk '/Mem:/{print $3}') swap=$(free -m | awk '/Swap:/{print $3}') gpu=$(nvidia-smi --query-gpu=memory.used,temperature.gpu,utilization.gpu --format=csv,noheader,nounits)"
   sync; sleep 1
 done > ~/xarm6_lab/logs/mem_$T.log ) &
M=$!
trap 'kill $M 2>/dev/null' EXIT
EXTRA=()
if [ $# -ge 4 ]; then EXTRA=(--resume --load_run "$3" --checkpoint "$4"); fi
echo "Entrenando $ITER iteraciones semilla=$SEMILLA ${EXTRA[*]} | log: ~/xarm6_lab/logs/train_$T.log (no pulsar Ctrl+C)"
PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/xarm6_lab systemd-inhibit --what=sleep:idle --who=entrenar.sh --why="entrenamiento Isaac Lab" systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
 ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Xarm6-Pinza3-Tomate-v0 \
 --external_callback xarm6_tasks.registro.registrar --num_envs 1024 --max_iterations "$ITER" --seed "$SEMILLA" --headless "${EXTRA[@]}" \
 > ~/xarm6_lab/logs/train_$T.log 2>&1
S=$?
# 11-dic: genera el CSV de la corrida (cada 25 it) y deja una copia en el repo; no cambia el codigo de salida
NUEVA=$(ls -t ~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate | head -n 1)
bash ~/xarm6_lab/tabla_resultados_entrenamiento.sh "$NUEVA" 25 >/dev/null 2>&1 || true
mkdir -p ~/xarm6_lab/resultados/entrenamiento_csv/"$NUEVA" && cp ~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/"$NUEVA"/tabla_cada25.csv ~/xarm6_lab/resultados/entrenamiento_csv/"$NUEVA"/ 2>/dev/null || true
echo "salida: $S | semilla: $SEMILLA | iteraciones en el log: $(grep -c 'Learning iteration' ~/xarm6_lab/logs/train_$T.log) | carpeta nueva: $(ls -t ~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate | head -n 1)"
