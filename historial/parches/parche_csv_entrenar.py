import os, shutil
base = os.path.expanduser("~/xarm6_lab")
bloque = '''# 11-dic: genera el CSV de la corrida (cada 25 it) y deja una copia en el repo; no cambia el codigo de salida
NUEVA=$(ls -t ~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate | head -n 1)
bash ~/xarm6_lab/tabla_resultados_entrenamiento.sh "$NUEVA" 25 >/dev/null 2>&1 || true
mkdir -p ~/xarm6_lab/resultados/entrenamiento_csv/"$NUEVA" && cp ~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/"$NUEVA"/tabla_cada25.csv ~/xarm6_lab/resultados/entrenamiento_csv/"$NUEVA"/ 2>/dev/null || true
'''
for nom in ("entrenar.sh", "entrenar_semilla.sh"):
    f = os.path.join(base, nom)
    L = open(f).read().split("\n")
    assert not any("tabla_resultados_entrenamiento" in l for l in L), nom + ": ya aplicado"
    idx = [i for i, l in enumerate(L) if l.startswith('echo "salida:')]
    assert len(idx) == 1, nom + ": %d lineas echo salida" % len(idx)
    assert any(l.strip() == "S=$?" for l in L[:idx[0]]), nom + ": no hay S=$? antes"
    shutil.copy(f, os.path.join(base, "historial/backups", nom + ".pre_csv"))
    L[idx[0]:idx[0]] = bloque.rstrip("\n").split("\n")
    open(f, "w").write("\n".join(L))
    print("OK", nom)
