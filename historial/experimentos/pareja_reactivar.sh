#!/bin/bash
# ADVERTENCIA (11-dic): este script copia un respaldo del 8-dic sobre el cfg actual y PIERDE los cambios posteriores (p. ej. el parche de error de posicion del 9-dic). No usar sin revisar.
# Vuelve el cfg al modo pareja activa (-1,5 / +2,0) usando el respaldo hecho el 8-dic.
set -eu
F=~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py
cp "$F.pre_control_sin_pareja" "$F"
echo "--- lineas 241-242:"
sed -n '241,242p' "$F" | cut -c1-150
echo "--- diff contra .pre_pareja (solo deben aparecer las 3 lineas de la pareja):"
diff "$F.pre_pareja" "$F" | cut -c1-120 || true
grep -n "auto_incl_max_deg" "$F" | cut -c1-150
