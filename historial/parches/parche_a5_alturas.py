"""27-nov: agrega a diagnostico_checkpoints.py altura del tomate [Z], acciones de los 6 joints [V6] y compuertas de altura [H]."""
import os, re, shutil, sys

p = os.path.expanduser("~/xarm6_lab/diagnostico_checkpoints.py")
bak = p + ".pre_a5b"
if os.path.exists(bak):
    sys.exit("ya existe " + bak + ": parche ya aplicado o copia previa; revisar antes de seguir")
s = open(p).read()

def uno(pat):
    f = list(re.finditer(pat, s, re.M))
    if len(f) != 1:
        sys.exit(f"ancla {pat!r}: {len(f)} coincidencias (se esperaba 1); no se toca nada")
    return f[0]

m_ini = uno(r"^([ \t]*)a5 = torch\.zeros\(T, n, device=dev\)\n")
m_set = uno(r"^([ \t]*)g5\[t\] = accion_muneca_en_pinza\(u, cols=\(4,\)\)\n")
m_res = uno(r"^([ \t]*)res\.update\(a5=a5\.cpu\(\), g5=g5\.cpu\(\)\)\n")
m_t5 = uno(r"^([ \t]*)T5 = A5\.shape\[0\]\n")

def bloque(ind, lineas):
    return "".join(ind + l + "\n" for l in lineas)

resumen = [
    'ZH = torch.cat([r["zh"] for r in rs], dim=1)',
    'AA = torch.cat([r["aa"] for r in rs], dim=1)',
    "if nl > 0:",
    "    pts = [t for t in (20, 30, 40, 50, 60, 90, 120, T5) if t <= T5]",
    '    txt = " ".join(f"{t}:{100 * float(ZH[t - 1][lev].mean()):.1f}" for t in pts)',
    '    print(f"[Z] {nombre} altura del tomate (cm) por paso -> {txt}")',
    "    for j in range(6):",
    "        raw = float(AA[60:, :, j][:, lev].abs().sum(0).mean())",
    "        net = float(AA[60:, :, j][:, lev].sum(0).mean())",
    '        print(f"[V6] {nombre} joint{j + 1} pasos 61-fin: sum|a| {raw:.2f} | neta {net:+.2f}")',
    "    for h in (0.05, 0.07, 0.09):",
    "        gh = G5 * (ZH > h).float()",
    "        t1 = float(gh[19:50][:, lev].sum(0).mean())",
    "        t2 = float(gh[50:][:, lev].sum(0).mean())",
    '        print(f"[H] {nombre} compuerta tomate>{100 * h:.0f} cm: sum|a5| pasos 20-50 {t1:.2f} | 51-fin {t2:.2f} | costo/episodio a peso -1: {0.02 * (t1 + t2):.3f}")',
]

# de atras hacia adelante
s = s[:m_t5.end()] + bloque(m_t5.group(1), resumen) + s[m_t5.end():]
s = s[:m_res.end()] + bloque(m_res.group(1), ["res.update(zh=zh.cpu(), aa=aa.cpu())"]) + s[m_res.end():]
s = s[:m_set.end()] + bloque(m_set.group(1), [
    "zh[t] = tomate.data.root_pos_w.torch[:, 2] - z0",
    "aa[t] = _tensor(u.action_manager.action)[:, :6]",
]) + s[m_set.end():]
s = s[:m_ini.end()] + bloque(m_ini.group(1), [
    "zh = torch.zeros(T, n, device=dev)",
    "aa = torch.zeros(T, n, 6, device=dev)",
]) + s[m_ini.end():]

shutil.copy(p, bak)
open(p, "w").write(s)
print("parche aplicado; copia en", bak)
