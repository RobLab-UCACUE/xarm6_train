"""2-dic: copia un checkpoint con sigma de joint1 (base) fijada a un valor. No sobrescribe nada.
Uso: ~/IsaacLab/isaaclab.sh -p ~/xarm6_lab/subir_std_joint1.py <corrida>/<model_N.pt> <sigma_joint1>
Crea <corrida>/<model_N>_std.pt (como subir_std_base.py, pero parametrizado)."""
import os, sys, torch

if len(sys.argv) != 3:
    sys.exit("Uso: subir_std_joint1.py <corrida>/<model_N.pt> <sigma_joint1>")
base = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
src = os.path.join(base, sys.argv[1])
valor = float(sys.argv[2])
dst = src[:-3] + "_std.pt"
if not os.path.exists(src):
    sys.exit("No existe: " + src)
if os.path.exists(dst):
    sys.exit("Ya existe (no se sobrescribe): " + dst)
ck = torch.load(src, map_location="cpu", weights_only=False)
sp = ck["actor_state_dict"]["distribution.std_param"]
print("antes  :", [round(float(x), 4) for x in sp])
assert sp.numel() == 7 and float(sp.min()) > 0 and float(sp.max()) < 1.0, "std_param no parece sigma directa"
assert 0.0 < valor < 1.0, "sigma fuera de rango"
sp[0] = valor  # solo joint1 (base)
print("despues:", [round(float(x), 4) for x in sp])
torch.save(ck, dst)
print("guardado:", dst, "| iter en el checkpoint:", ck.get("iter"))
