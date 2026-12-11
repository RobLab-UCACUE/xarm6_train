#!/usr/bin/env python3
"""2-dic: crea diagnostico_q1_checkpoint.py a partir de diagnostico_q1_por_posicion.py.
Cambios: (1) carga checkpoints model_N.pt con cargar_mlp (copiada de diagnostico_trayectoria_altura.py) en vez de torch.jit.load;
(2) semilla fija 1000 antes del reset (mismos tomates para todos los modelos). El original no se toca."""
import os, sys, py_compile

d = os.path.expanduser("~/xarm6_lab")
src = open(os.path.join(d, "diagnostico_q1_por_posicion.py")).read()

old1 = "    pol = torch.jit.load(ruta, map_location=dev)\n    pol.eval()\n"
new1 = "    pol = cargar_mlp(ruta, dev)\n"
old2 = "    with torch.inference_mode():\n        obs, _ = env.reset()\n"
new2 = "    torch.manual_seed(1000)\n    with torch.inference_mode():\n        obs, _ = env.reset()\n"
old3 = "def obs_pol(obs):\n"
new3 = '''def cargar_mlp(ruta, dev):
    import torch.nn as nn
    d = torch.load(ruta, map_location=dev, weights_only=False)
    sd = {k[4:]: v for k, v in d["actor_state_dict"].items() if k.startswith("mlp.")}
    mlp = nn.Sequential(nn.Linear(sd["0.weight"].shape[1], 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                        nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 7)).to(dev)
    mlp.load_state_dict(sd)
    mlp.eval()
    return mlp


def obs_pol(obs):
'''

for nombre, old in (("jit.load", old1), ("reset", old2), ("obs_pol", old3)):
    n = src.count(old)
    if n != 1:
        sys.exit("ERROR: el texto '%s' aparece %d veces (se esperaba 1). No se creo nada." % (nombre, n))

out = src.replace(old1, new1).replace(old2, new2).replace(old3, new3)
dest = os.path.join(d, "diagnostico_q1_checkpoint.py")
open(dest, "w").write(out)
py_compile.compile(dest, doraise=True)
print("OK: creado", dest, "(compila)")
