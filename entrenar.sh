#!/bin/bash
# Entrenamiento estandar Xarm6-Pinza3-Tomate-v0 con tope de RAM y registro de RAM/GPU.
# Uso:   bash ~/xarm6_lab/entrenar.sh <iteraciones> [carpeta_a_reanudar model_N.pt]
# Nota:  al reanudar, <iteraciones> son ADICIONALES.
set -u
ITER=${1:?Falta el numero de iteraciones}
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
if [ $# -ge 3 ]; then EXTRA=(--resume --load_run "$2" --checkpoint "$3"); fi
echo "Entrenando $ITER iteraciones ${EXTRA[*]} | log: ~/xarm6_lab/logs/train_$T.log (no pulsar Ctrl+C)"
PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/xarm6_lab systemd-inhibit --what=sleep:idle --who=entrenar.sh --why="entrenamiento Isaac Lab" systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Xarm6-Pinza3-Tomate-v0 \
  --external_callback xarm6_tasks.registro.registrar --num_envs 1024 --max_iterations "$ITER" --headless "${EXTRA[@]}" \
  > ~/xarm6_lab/logs/train_$T.log 2>&1
S=$?
# 11-dic: genera el CSV de la corrida (cada 25 it) y deja una copia en el repo; no cambia el codigo de salida
NUEVA=$(ls -t ~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate | head -n 1)
bash ~/xarm6_lab/tabla_resultados_entrenamiento.sh "$NUEVA" 25 >/dev/null 2>&1 || true
mkdir -p ~/xarm6_lab/resultados/entrenamiento_csv/"$NUEVA" && cp ~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/"$NUEVA"/tabla_cada25.csv ~/xarm6_lab/resultados/entrenamiento_csv/"$NUEVA"/ 2>/dev/null || true
echo "salida: $S | iteraciones en el log: $(grep -c 'Learning iteration' ~/xarm6_lab/logs/train_$T.log) | carpeta nueva: $(ls -t ~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate | head -n 1)"
