import os, py_compile, shutil
f = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(f, os.path.expanduser("~/xarm6_lab/historial/backups/lift_pinza3_cfg.py.pre_inverso"))
L = open(f).read().split("\n")
assert not any("empezar_sobre_tomate" in l for l in L), "ya esta aplicado"
def unica(pref):
    idx = [i for i, l in enumerate(L) if l.strip().startswith(pref)]
    assert len(idx) == 1, "%s: %d coincidencias" % (pref, len(idx))
    return idx[0]
# 3 cambios, de abajo hacia arriba para no mover indices
i = unica("self.events.reset_tomate_anillo = EventTerm(")
ind = L[i][: len(L[i]) - len(L[i].lstrip())]
L[i + 1:i + 1] = [
    ind[:-4] + "if INVERSO_PROB > 0:  # 11-dic: curriculo inverso por posicion (arranca sobre el tomate); va DESPUES del anillo",
    ind + "self.events.empezar_sobre_tomate = EventTerm(func=empezar_sobre_tomate, mode='reset', params={'prob': INVERSO_PROB, 'tabla': '~/xarm6_lab/xarm6_tasks/tabla_previo_pinza3.json'})",
]
i = unica("ANILLO_TOMATE = ")
L.insert(i + 1, "INVERSO_PROB = float(_os.environ.get('XARM_INVERSO_PROB', '0'))  # 11-dic: fraccion de episodios que empiezan sobre el tomate; 0 = apagado")
i = unica("from xarm6_tasks.eventos_pinza3 import")
assert "reset_tomate_anillo" in L[i]
L[i] = L[i].replace("reset_tomate_anillo", "reset_tomate_anillo, empezar_sobre_tomate", 1)
open(f, "w").write("\n".join(L))
py_compile.compile(f, doraise=True)
print("OK cfg compilado")
