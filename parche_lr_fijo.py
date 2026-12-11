import ast, os, shutil
p = os.path.expanduser("~/xarm6_lab/xarm6_tasks/agentes_ppo.py")
s = open(p).read()
cambios = [
    ("learning_rate=1.0e-4,", "learning_rate=5.0e-5,  # 25-nov: lr fijo (el adaptativo se pegaba a 1e-5 por la sigma de la muneca)"),
    ('schedule="adaptive",', 'schedule="fixed",'),
]
for viejo, nuevo in cambios:
    assert s.count(viejo) == 1, f"{viejo}: {s.count(viejo)} coincidencias"
    s = s.replace(viejo, nuevo)
ast.parse(s)
shutil.copy(p, p + ".pre_lr_fijo")
open(p, "w").write(s)
print("parche aplicado; copia:", p + ".pre_lr_fijo")
