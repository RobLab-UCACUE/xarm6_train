"""27-nov: diagnostico_lado_positivo.py -> geometria en el punto de mayor acercamiento y al final; lista de fallos corregida."""
import os, re, shutil, sys

p = os.path.expanduser("~/xarm6_lab/diagnostico_lado_positivo.py")
bak = p + ".pre_acercamiento"
if os.path.exists(bak):
    sys.exit("ya existe " + bak + ": parche ya aplicado o copia previa; revisar antes de seguir")
s = open(p).read()

def uno(pat):
    f = list(re.finditer(pat, s, re.M))
    if len(f) != 1:
        sys.exit(f"ancla {pat!r}: {len(f)} coincidencias (se esperaba 1); no se toca nada")
    return f[0]

m_keys = uno(r'\("ex", "ey", "ez", "dist", "cierre", "lift", "q1", "tilt"\)')
m_tilt = uno(r'^([ \t]*)reg\["tilt"\]\[t\] = [^\n]*\n')
m_lf = uno(r'^([ \t]*)liftfin = reg\["lift"\]\[-1\]\n')
m_res = uno(r'liftfin=liftfin \* 100\.0\)')
m_mz = uno(r'^([ \t]*)mz = v & \(d\["dy"\] >= 3\.0\) & ~d\["lev"\]\n')
m_hd = uno(r'^([ \t]*)print\("\[D\] fallos con dy>3[^\n]*\n')
m_row = uno(r'^([ \t]*)print\(f"\[D\]   \{float\(d\[\'dy\'\]\[i\]\)[^\n]*\n')

def bl(ind, lineas):
    return "".join(ind + l + "\n" for l in lineas)

resumen_nuevo = '''
print("[D] --- en el punto de MAYOR ACERCAMIENTO (paso de dist minima): n | paso | ey | ex | ez | dist min | incl | q1-rumbo | cierre max | accion pinza ---")
for nz, mz in zonas:
    for no, mo in (("levantados", d["lev"]), ("NO levantados", ~d["lev"])):
        m = v & mz & mo
        if int(m.sum()) == 0:
            continue
        print(f"[D] {nz} {no}: n {int(m.sum())} | paso {media(d['tm'], m):.0f} | ey {media(d['ey_m'], m):+.2f} | ex {media(d['ex_m'], m):+.2f} | ez {media(d['ez_m'], m):+.2f} | dmin {media(d['mind'], m):.2f} | incl {media(d['tilt_m'], m):.1f} | q1-rumbo {media(d['q1_m'] - d['ang'], m):+.2f} | cierre max {media(d['cmax'], m):.2f} | a_pinza {media(d['ap_m'], m):+.2f}")
print("[D] --- al FINAL (ultimo paso): n | ey | ex | ez | accion pinza ---")
for nz, mz in zonas:
    for no, mo in (("levantados", d["lev"]), ("NO levantados", ~d["lev"])):
        m = v & mz & mo
        if int(m.sum()) == 0:
            continue
        print(f"[D] {nz} {no}: n {int(m.sum())} | ey {media(d['ey_f'], m):+.2f} | ex {media(d['ex_f'], m):+.2f} | ez {media(d['ez_f'], m):+.2f} | a_pinza {media(d['ap_f'], m):+.2f}")
'''
resumen_nuevo = "".join(m_mz.group(1) + l + "\n" if l else "\n" for l in resumen_nuevo.strip("\n").split("\n"))

hd_nuevo = 'print("[D] fallos con dy>3 (primeros 14), en el punto de mayor acercamiento: dy | rumbo | paso | ey | ex | ez | dist min | incl | cierre max | a_pinza | ey/ex/ez al final")\n'
row_nuevo = ("print(f\"[D]   {float(d['dy'][i]):+.1f} | {float(d['ang'][i]):+.1f} | {int(d['tm'][i])} | {float(d['ey_m'][i]):+.2f} | "
             "{float(d['ex_m'][i]):+.2f} | {float(d['ez_m'][i]):+.2f} | {float(d['mind'][i]):.2f} | {float(d['tilt_m'][i]):.1f} | "
             "{float(d['cmax'][i]):.2f} | {float(d['ap_m'][i]):+.2f} | {float(d['ey_f'][i]):+.2f}/{float(d['ex_f'][i]):+.2f}/{float(d['ez_f'][i]):+.2f}\")\n")

nuevo_res = ('liftfin=liftfin * 100.0, tm=im.float(), ey_m=gm("ey"), ex_m=gm("ex"), ez_m=gm("ez"), tilt_m=gm("tilt"), q1_m=gm("q1"), '
             'ap_m=gm("ap"), cmax=reg["cierre"].max(0).values, ey_f=reg["ey"][-1], ex_f=reg["ex"][-1], ez_f=reg["ez"][-1], ap_f=reg["ap"][-1])')

# de atras hacia adelante (posiciones crecientes en el archivo: keys < tilt < lf < res < mz < hd < row)
s = s[:m_row.start()] + m_row.group(1) + row_nuevo + s[m_row.end():]
s = s[:m_hd.start()] + m_hd.group(1) + hd_nuevo + s[m_hd.end():]
s = s[:m_mz.start()] + resumen_nuevo + s[m_mz.start():]
s = s[:m_res.start()] + nuevo_res + s[m_res.end():]
s = s[:m_lf.end()] + bl(m_lf.group(1), ["im = reg[\"dist\"].argmin(0)", "gm = lambda k: reg[k][im, ar]"]) + s[m_lf.end():]
s = s[:m_tilt.end()] + bl(m_tilt.group(1), ['reg["ap"][t] = _tensor(u.action_manager.action)[:, 6]']) + s[m_tilt.end():]
s = s[:m_keys.start()] + '("ex", "ey", "ez", "dist", "cierre", "lift", "q1", "tilt", "ap")' + s[m_keys.end():]

shutil.copy(p, bak) if False else None
