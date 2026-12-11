import os, shutil, subprocess
p = os.path.expanduser("~/timelapse_v2.sh")
shutil.copy(p, p + ".pre_salida")
s = open(p).read()
viejo = 'OUT="$RUN/timelapse"\nmkdir -p "$OUT"\n'
nuevo = '''VISTA="${CAMARA:-cerca}"
SALIDA="${4:-timelapse_$VISTA}"
OUT="$RUN/$SALIDA"
if [ -d "$OUT" ]; then
  n=1; while [ -d "${OUT}_v$n" ]; do n=$((n+1)); done
  mv "$OUT" "${OUT}_v$n"; echo "Anterior archivada: ${SALIDA}_v$n"
fi
mkdir -p "$OUT"
'''
assert s.count(viejo) == 1, f"bloque OUT: {s.count(viejo)} coincidencias"
s = s.replace(viejo, nuevo)
viejo2 = 'echo "Checkpoints a grabar: ${#SEL[@]}"\n'
nuevo2 = viejo2 + 'echo "Vista: $VISTA -> salida: $OUT"\n'
assert s.count(viejo2) == 1
s = s.replace(viejo2, nuevo2)
open(p, "w").write(s)
r = subprocess.run(["bash", "-n", p], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
print("parche aplicado; copia:", p + ".pre_salida")
