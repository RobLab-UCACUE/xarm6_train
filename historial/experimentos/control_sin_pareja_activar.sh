#!/bin/bash
# ADVERTENCIA (11-dic): usa las lineas fijas 241-242 del cfg; el cfg ha cambiado desde el 8-dic. Revisar antes de usar.
# Control sin pareja (8-dic): pone weight=0.0 en empuje_tomate y alineacion_lateral.
# Respaldo: lift_pinza3_cfg.py.pre_control_sin_pareja (con la pareja activa, -1,5 / +2,0).
set -eu
F=~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py
cp -n "$F" "$F.pre_control_sin_pareja"
sed -i '241s/weight=-1\.5,/weight=0.0,/; 242s/weight=2\.0,/weight=0.0,/' "$F"
echo "--- lineas 241-242 tras el cambio:"
sed -n '241,242p' "$F" | cut -c1-150
echo "--- diff contra el respaldo:"
diff "$F.pre_control_sin_pareja" "$F" | cut -c1-150 || true
