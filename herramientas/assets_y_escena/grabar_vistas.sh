#!/bin/bash
# Uso: grabar_vistas.sh <carpeta_corrida> [cada=100] [velocidad=1]
R="${1:?falta carpeta de la corrida}"; CADA="${2:-100}"; VEL="${3:-1}"
echo "== Camara en el cfg =="; grep -n "self.viewer" ~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py | cut -c1-110
for V in todos cerca; do
  echo; echo "########## VISTA: $V ##########"
  CAMARA=$V bash ~/timelapse_v2.sh "$R" "$CADA" "$VEL" || { echo "ERROR en vista $V"; exit 1; }
done
echo; echo "== Resultados =="; ls -d "$R"/timelapse_* | sed 's|.*/|   |'
