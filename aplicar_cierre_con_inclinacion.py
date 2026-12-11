"""2-dic: opcion C. Condiciona el cierre automatico a una inclinacion maxima (grados desde la vertical).
Uso: python3 ~/xarm6_lab/aplicar_cierre_con_inclinacion.py <grados>     (0 = desactivado)
Idempotente: la primera vez aplica el parche; despues solo cambia el numero. Copias .pre_cierre_incl (solo si no existen).
Todo o nada: si un ancla no aparece exactamente una vez, no escribe nada."""
import difflib
import os
import re
import shutil
import sys

DIR = os.path.expanduser("~/xarm6_lab/xarm6_tasks")
ACC = os.path.join(DIR, "acciones_pinza3.py")
CFG = os.path.join(DIR, "lift_pinza3_cfg.py")

A1 = "cerrar = (dxy < self.cfg.auto_dxy) & (dz > self.cfg.auto_dz_min) & (dz < self.cfg.auto_dz_max)"
A2 = "auto_reabre: float = 0.05  # m, si el tomate se aleja mas, se reabre (perdido)"
B1 = 'AcoplePinza3Cfg(asset_name="robot", auto_cierre=True)'

NUEVO_CODIGO = """
        if self.cfg.auto_incl_max_deg > 0.0:  # 2-dic (opcion C): no dispara el cierre si la pinza esta mas inclinada que el maximo
            from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo  # import local: evita importacion circular
            eje = tuple(self._env.cfg.rewards.pinza_vertical.params["eje_local"])  # mismo eje que la recompensa
            cos_i = pinza_hacia_abajo(self._env, eje_local=eje, potencia=1.0)
            incl = torch.rad2deg(torch.acos(cos_i.clamp(0.0, 1.0)))
            cerrar = cerrar & (incl < self.cfg.auto_incl_max_deg)"""

NUEVO_CAMPO = """
    auto_incl_max_deg: float = 0.0  # 2-dic (opcion C): > 0 = el cierre automatico exige inclinacion < este valor (grados desde la vertical); 0 = desactivado"""


def leer(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def unico(texto, ancla, donde):
    n = texto.count(ancla)
    if n != 1:
        sys.exit(f"ABORTADO (no se escribio nada): el ancla aparece {n} veces en {donde}:\n  {ancla}")


def main():
    if len(sys.argv) != 2:
        sys.exit("Uso: python3 aplicar_cierre_con_inclinacion.py <grados>   (0 = desactivado)")
    umbral = float(sys.argv[1])
    if umbral < 0:
        sys.exit("El umbral no puede ser negativo")
    acc, cfg = leer(ACC), leer(CFG)
    acc_n, cfg_n = acc, cfg

    if "auto_incl_max_deg" not in acc:
        unico(acc, A1, "acciones_pinza3.py")
        unico(acc, A2, "acciones_pinza3.py")
        acc_n = acc_n.replace(A1, A1 + NUEVO_CODIGO).replace(A2, A2 + NUEVO_CAMPO)

    if re.search(r"auto_incl_max_deg=[0-9.]+", cfg):
        cfg_n = re.sub(r"auto_incl_max_deg=[0-9.]+", f"auto_incl_max_deg={umbral}", cfg, count=1)
    else:
        unico(cfg, B1, "lift_pinza3_cfg.py")
        cfg_n = cfg.replace(B1, f'AcoplePinza3Cfg(asset_name="robot", auto_cierre=True, auto_incl_max_deg={umbral})')

    for ruta, nuevo in ((ACC, acc_n), (CFG, cfg_n)):
        compile(nuevo, ruta, "exec")  # falla aqui si hay error de sintaxis, antes de escribir

    for ruta, viejo, nuevo in ((ACC, acc, acc_n), (CFG, cfg, cfg_n)):
        if nuevo == viejo:
            print(f"sin cambios: {os.path.basename(ruta)}")
            continue
        if not os.path.exists(ruta + ".pre_cierre_incl"):
            shutil.copy2(ruta, ruta + ".pre_cierre_incl")
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(nuevo)
        print(f"--- diff {os.path.basename(ruta)} ---")
        sys.stdout.writelines(difflib.unified_diff(viejo.splitlines(True), nuevo.splitlines(True), "antes", "despues", n=1))
    print(f"OK: auto_incl_max_deg = {umbral}")


main()
