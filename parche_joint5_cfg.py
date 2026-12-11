"""27-nov: registra en lift_pinza3_cfg.py el termino muneca_joint5 (accion_joint5_levantado, peso fijo -12)."""
import os, re, shutil, sys

base = os.path.expanduser("~/xarm6_lab/xarm6_tasks/")
rec = open(base + "recompensas_pinza3.py").read()
if len(re.findall(r"^def accion_joint5_levantado\(", rec, re.M)) != 1:
    sys.exit("la funcion accion_joint5_levantado no aparece exactamente una vez en recompensas_pinza3.py; no se toca nada")

p = base + "lift_pinza3_cfg.py"
bak = p + ".pre_joint5"
if os.path.exists(bak):
    sys.exit("ya existe " + bak + ": parche ya aplicado o copia previa; revisar antes de seguir")
s = open(p).read()

def uno(pat):
    f = list(re.finditer(pat, s, re.M))
    if len(f) != 1:
        sys.exit(f"ancla {pat!r}: {len(f)} coincidencias (se esperaba 1); no se toca nada")
    return f[0]

m_imp = uno(r"^from xarm6_tasks\.recompensas_pinza3 import accion_muneca_l1, accion_muneca_golpe_l2, accion_muneca_en_pinza, accion_muneca_en_ascenso[^\n]*\n")
m_cur = uno(r"^([ \t]*)self\.curriculum\.ascenso_rampa = [^\n]*\n")

nuevo = (m_cur.group(1)
         + 'self.rewards.muneca_joint5 = RewTerm(func=accion_joint5_levantado, weight=-12.0, '
         + 'params={"z_reposo": Z_TOMATE_REPOSO, "h_ini": 0.07, "h_fin": 0.09})  '
         + '# 27-nov: camino de joint5 con el tomate sujeto y levantado (rampa +7..+9 cm); peso fijo -12\n')
# de atras hacia adelante
s = s[:m_cur.end()] + nuevo + s[m_cur.end():]
s = s[:m_imp.end()] + "from xarm6_tasks.recompensas_pinza3 import accion_joint5_levantado  # 27-nov\n" + s[m_imp.end():]

shutil.copy(p, bak)
open(p, "w").write(s)
print("parche aplicado; copia en", bak)
