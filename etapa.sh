#!/bin/bash
# Atajos para las etapas del tomate (usan entrenar.sh, evaluar_modelo_suelto_semilla.sh y grabar_vistas.sh).
#   bash ~/xarm6_lab/etapa.sh entrenar <etapa> <ayuda> <corrida> <model_N.pt> [iter=300]
#   bash ~/xarm6_lab/etapa.sh evaluar  <etapa> <etiqueta> <corrida/model_N.pt> [semilla=3000]
#   bash ~/xarm6_lab/etapa.sh grabar   <etapa> <corrida> [cada=1000]
# <etapa>: etapa1 | etapa2 | completa | "rmin,rmax,angmin,angmax" (m, m, grados, grados)
# <ayuda>: fraccion de episodios que empiezan sobre el tomate (0 = sin ayuda, 0.5 = la mitad)
set -u
ACC=${1:?falta la accion: entrenar | evaluar | grabar}
ET=${2:?falta la etapa}
case "$ET" in
  etapa1)   export XARM_ANILLO="0.46,0.55,-10,10" ;;
  etapa2)   export XARM_ANILLO="0.42,0.60,-35,35" ;;
  completa) export XARM_ANILLO="0.376,0.65,-85,85" ;;
  *,*,*,*)  export XARM_ANILLO="$ET" ;;
  *) echo "etapa desconocida: $ET"; exit 1 ;;
esac
export XARM_INVERSO_PROB=0
echo "etapa: $ET | XARM_ANILLO=$XARM_ANILLO"
case "$ACC" in
  entrenar)
    export XARM_INVERSO_PROB=${3:?falta la ayuda (0 o 0.5)}
    bash ~/xarm6_lab/entrenar.sh "${6:-300}" "${4:?falta la corrida}" "${5:?falta model_N.pt}" ;;
  evaluar)
    bash ~/xarm6_lab/evaluacion/evaluar_modelo_suelto_semilla.sh "${3:?falta la etiqueta}" "${4:?falta corrida/model_N.pt}" "${5:-3000}" ;;
  grabar)
    bash ~/xarm6_lab/herramientas/assets_y_escena/grabar_vistas.sh "$HOME/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/${3:?falta la corrida}" "${4:-1000}" 1 ;;
  *) echo "accion desconocida: $ACC"; exit 1 ;;
esac
