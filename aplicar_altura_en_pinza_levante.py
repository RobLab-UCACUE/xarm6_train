"""2-dic (opcion B): cambia el parametro 'levante' (metros) de la recompensa altura_en_pinza en lift_pinza3_cfg.py.
Uso: python3 ~/xarm6_lab/aplicar_altura_en_pinza_levante.py <metros>     (p. ej. 0.08; el valor anterior es LEVANTE_MIN)
Idempotente: se puede repetir con otro valor. Copia .pre_altura8 solo la primera vez. Todo o nada."""
import difflib
import os
import re
import shutil
import sys

CFG = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")


def main():
    if len(sys.argv) != 2:
        sys.exit("Uso: python3 aplicar_altura_en_pinza_levante.py <metros>")
    valor = float(sys.argv[1])
    if not 0.01 <= valor <= 0.30:
        sys.exit("El valor debe estar entre 0.01 y 0.30 m")
    with open(CFG, encoding="utf-8") as f:
        src = f.read()
    lineas = src.split("\n")
    idx = [i for i, l in enumerate(lineas) if l.lstrip().startswith("self.rewards.altura_en_pinza = RewTerm(")]
    if len(idx) != 1:
        sys.exit(f"ABORTADO (no se escribio nada): hay {len(idx)} lineas 'self.rewards.altura_en_pinza = RewTerm(' en el cfg")
    i = idx[0]
    l = lineas[i]
    m = re.search(r'"levante": ([^,}]+)', l)
    if not m:
        sys.exit(f"ABORTADO (no se escribio nada): no se encontro \"levante\" en la linea:\n  {l}")
    nuevo = l[:m.start(1)] + repr(valor) + l[m.end(1):]
    if "#" not in nuevo:
        nuevo += "  # 2-dic (B): levante en metros (antes LEVANTE_MIN); la recompensa crece hasta +levante"
    lineas[i] = nuevo
    out = "\n".join(lineas)
    compile(out, CFG, "exec")
    if out == src:
        print("sin cambios")
        return
    if not os.path.exists(CFG + ".pre_altura8"):
        shutil.copy2(CFG, CFG + ".pre_altura8")
    with open(CFG, "w", encoding="utf-8") as f:
        f.write(out)
    print("--- diff lift_pinza3_cfg.py ---")
    sys.stdout.writelines(difflib.unified_diff(src.splitlines(True), out.splitlines(True), "antes", "despues", n=0))
    print(f"\nOK: levante = {valor}")


main()
