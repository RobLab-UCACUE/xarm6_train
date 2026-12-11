"""27-nov: agrega a diagnostico_articulaciones.py la accion de joint5 por tramos ([A5])."""
import os, re, shutil, sys

p = os.path.expanduser("~/xarm6_lab/diagnostico_articulaciones.py")
bak = p + ".pre_a5"
if os.path.exists(bak):
    sys.exit("ya existe " + bak + ": parche ya aplicado o copia previa; revisar antes de seguir")
s = open(p).read()

pats = {
    "zs_init": r"^([ \t]*)zs = torch\.zeros\(T, n, device=dev\)\n",
    "zs_set": r"^([ \t]*)zs\[t\] = lfin\n",
    "ok": r"^([ \t]*)ok = lfin > UMBRAL\n",
}
ms = {}
for k, pat in pats.items():
    found = list(re.finditer(pat, s, re.M))
    if len(found) != 1:
        sys.exit(f"ancla '{k}': {len(found)} coincidencias (se esperaba 1); no se toca nada")
    ms[k] = found[0]

def bloque(ind, lineas):
    return "".join(ind + l + "\n" for l in lineas)

resumen = [
    "m5 = ok & v",
    'print(f"[A5] episodios levantados y vivos: {int(m5.sum())} de {n}")',
    "if int(m5.sum()) > 0:",
    "    dt5 = float(u.step_dt)",
    '    for nom5, (i0, i1) in (("20-50", (19, 50)), ("50-120", (50, 120)), ("120-240", (120, 240))):',
    "        i1 = min(i1, T)",
    "        if i1 <= i0:",
    "            continue",
    "        raw = float(a5[i0:i1][:, m5].abs().sum(0).mean())",
    "        net = float(a5[i0:i1][:, m5].sum(0).mean())",
    "        gat = float(g5[i0:i1][:, m5].sum(0).mean())",
    '        print(f"[A5] pasos {nom5}: sum|a5| {raw:.2f} | sum a5 neta {net:+.2f} | sum|a5| con tomate sujeto {gat:.2f} | costo a peso -1: {dt5 * gat:.3f}")',
]

# insertar de atras hacia adelante para no mover los indices
m = ms["ok"]
s = s[:m.end()] + bloque(m.group(1), resumen) + s[m.end():]
m = ms["zs_set"]
s = s[:m.end()] + bloque(m.group(1), [
    "a5[t] = _t5(u.action_manager.action)[:, 4]",
    "g5[t] = _g5(u, cols=(4,))",
]) + s[m.end():]
m = ms["zs_init"]
s = s[:m.end()] + bloque(m.group(1), [
    "from xarm6_tasks.recompensas_pinza3 import _tensor as _t5, accion_muneca_en_pinza as _g5",
    "a5 = torch.zeros(T, n, device=dev)",
    "g5 = torch.zeros(T, n, device=dev)",
]) + s[m.end():]

shutil.copy(p, bak)
open(p, "w").write(s)
print("parche aplicado; copia en", bak)
