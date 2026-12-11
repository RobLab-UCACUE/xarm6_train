#!/bin/bash
# 3-dic: cargar_mlp lee el numero de entradas del checkpoint (37 o 40) en vez de fijarlo en 37.
# Copia .pre_ee3 de cada archivo; no sobrescribe copias existentes. No toca escalar_checkpoint_obs.py ni verificar_escala_obs.py.
cd ~/xarm6_lab || exit 1
for f in $(grep -l "nn.Linear(37, 256)" *.py | grep -v "escalar_checkpoint_obs\|verificar_escala_obs"); do
  if [ -e "$f.pre_ee3" ]; then echo "ya existe copia, salto: $f"; continue; fi
  cp -p "$f" "$f.pre_ee3"
  sed -i 's/nn\.Linear(37, 256)/nn.Linear(sd["0.weight"].shape[1], 256)/' "$f"
  echo "ok $f"
done
sed -i 's/if c != 37 or /if c != cargar_mlp(ruta, dev)[0].in_features or /' diagnostico_sensibilidad_obs.py
echo "--- lineas cambiadas ---"
grep -n 'shape\[1\], 256\|in_features' *.py | grep -v "escalar_checkpoint_obs\|verificar_escala_obs"
echo "--- sintaxis ---"
for f in $(ls *.py.pre_ee3 | sed 's/\.pre_ee3$//'); do python3 -m py_compile "$f" || echo "ERROR de sintaxis: $f"; done
echo "sintaxis revisada"
