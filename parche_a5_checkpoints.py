"""27-nov: agrega a diagnostico_checkpoints.py la accion de joint5 por tramos ([A5])."""
import os, re, shutil, sys

p = os.path.expanduser("~/xarm6_lab/diagnostico_checkpoints.py")
bak = p + ".pre_a5"
if os.path.exists(bak):
    sys.exit("ya existe " + bak + ": parche ya aplicado o copia previa; revisar antes de seguir")
s = open(p).read()

def uno(pat):
    f = list(re.finditer(pat, s, re.M))
    if len(f) != 1:
        sys.exit(f"ancla {pat!r}: {len(f)} coincidencias (se esperaba 1); no se toca nada")
    return f[0]

m_imp = uno(r"^from xarm6_tasks\.recompensas_pinza3 import pinza_hacia_abajo\n")
m_vivo = uno(r"^([ \t]*)vivo = torch\.ones\(n, dtype=torch\.bool, device=dev\)\n")
m_loop = uno(r"^([ \t]*)vivo &= ~\(term \| trunc\)\n")
m_res = uno(r"^([ \t]*)res\.update\(dy=dy\.cpu\(\).*\n")
m_prt = uno(r'^([ \t]*)print\(f"\[C\] \{nombre\} \|.*\n')

def bloque(ind, lineas):
    return "".join(ind + l + "\n" for l in lineas)

resumen = [
    'A5 = torch.cat([r["a5"] for r in rs], dim=1)',
    'G5 = torch.cat([r["g5"] for r in rs], dim=1)',
    "T5 = A5.shape[0]",
    "if nl > 0:",
    '    for nom5, (i0, i1) in (("20-50", (19, 50)), ("50-120", (50, 120)), ("120-fin", (120, T5))):',
    "        i1 = min(i1, T5)",
    "        if i1 <= i0:",
    "            continue",
    "        raw = float(A5[i0:i1][:, lev].abs().sum(0).mean())",
    "        net = float(A5[i0:i1][:, lev].sum(0).mean())",
    "        gat = float(G5[i0:i1][:, lev].sum(0).mean())",
    '        print(f"[A5] {nombre} pasos {nom5}: sum|a5| {raw:.2f} | neta {net:+.2f} | con tomate sujeto {gat:.2f} | costo/episodio a peso -1 (dt 0.02): {0.02 * gat:.3f}")',
]

# de atras hacia adelante para conservar los indices
s = s[:m_prt.end()] + bloque(m_prt.group(1), resumen) + s[m_prt.end():]
s = s[:m_res.end()] + bloque(m_res.group(1), ["res.update(a5=a5.cpu(), g5=g5.cpu())"]) + s[m_res.end():]
s = s[:m_loop.end()] + bloque(m_loop.group(1), [
    "a5[t] = _tensor(u.action_manager.action)[:, 4]",
    "g5[t] = accion_muneca_en_pinza(u, cols=(4,))",
]) + s[m_loop.end():]
s = s[:m_vivo.end()] + bloque(m_vivo.group(1), [
    "a5 = torch.zeros(T, n, device=dev)",
    "g5 = torch.zeros(T, n, device=dev)",
]) + s[m_vivo.end():]
s = s[:m_imp.start()] + "from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo, accion_muneca_en_pinza, _tensor\n" + s[m_imp.end():]

shutil.copy(p, bak)
open(p, "w").write(s)
print("parche aplicado; copia en", bak)
