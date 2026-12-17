"""17-dic: parche de lift_pinza3_cfg.py para la escalera (XARM_ESCALERA=1; apagado por defecto).

Hace 4 cambios (cada ancla se busca por linea, con strip, y debe aparecer EXACTAMENTE una vez):
  1. tras la linea `_PARAMS_ALTURAS = ...`: constantes de la escalera y sus parametros;
  2. tras el import de eventos_pinza3: import de escalera_pinza3;
  3. la linea `self.scene.banda = ...`: con ESCALERA crea 3 cajas cinematicas (escalon0..2) en vez de la banda;
  4. la linea `self.events.reset_tomate_anillo = ...`: con ESCALERA anade reset_escalones y usa reset_tomate_anillo_escalera.
Respaldo en ~/xarm6_lab/historial/backups/. No escribe nada si falla una comprobacion o si el resultado no compila.

Uso: python3 ~/xarm6_lab/historial/parches/parchear_escalera.py"""
import os
import shutil
import sys

CFG = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
RESPALDO_DIR = os.path.expanduser("~/xarm6_lab/historial/backups")

A_PARAMS = '_PARAMS_ALTURAS = dict(banda_x=BANDA_X, banda_y=BANDA_Y, z_banda=BANDA_Z + R_TOMATE, z_mesa=R_TOMATE, margen=MARGEN_BANDA) if ALTURAS else {}'
A_IMPORT = 'from xarm6_tasks.eventos_pinza3 import empezar_en_previo, reset_tomate_anillo, empezar_sobre_tomate  # B1+'
A_BANDA = 'self.scene.banda = _caja("Banda", (BANDA_X[1] - BANDA_X[0], BANDA_Y[1] - BANDA_Y[0], BANDA_Z), (bx, by, BANDA_Z / 2), (0.3, 0.3, 0.32))'
A_EVENTO = "self.events.reset_tomate_anillo = EventTerm(func=reset_tomate_anillo, mode='reset', params={'r_min': ANILLO_TOMATE[0], 'r_max': ANILLO_TOMATE[1], 'ang_deg': (ANILLO_TOMATE[2], ANILLO_TOMATE[3]), **_PARAMS_ALTURAS})"

BLOQUE_CONSTANTES = """ESCALERA = _os.environ.get('XARM_ESCALERA', '0') == '1'  # 17-dic: 1 = 3 escalones de altura variable (sorteada en cada reinicio) en lugar de la banda; necesita XARM_ALTURAS=1
ESC_H_MIN, ESC_H_MAX = 0.03, 0.15  # m, cara superior de cada escalon; PROVISIONAL (aprobado por el usuario 17-dic; alcance del brazo sin verificar)
ESC_ALTO = 0.30  # m, alto de cada caja cinematica (la cara superior se coloca moviendo la caja)
ESC_NOMBRES = ('escalon0', 'escalon1', 'escalon2')
ESC_Y_BORDES = tuple(BANDA_Y[0] + (BANDA_Y[1] - BANDA_Y[0]) * _k / 3 for _k in range(4))  # 3 franjas iguales a lo largo de y dentro de la huella de la banda
if ESCALERA and not ALTURAS:
    raise RuntimeError('XARM_ESCALERA=1 necesita XARM_ALTURAS=1')
_PARAMS_ESCALONES = dict(h_min=ESC_H_MIN, h_max=ESC_H_MAX, alto=ESC_ALTO, nombres=ESC_NOMBRES)
_PARAMS_ESCALERA = dict(x_rango=BANDA_X, y_bordes=ESC_Y_BORDES, r_tomate=R_TOMATE, margen=MARGEN_BANDA, z_banda_ref=BANDA_Z + R_TOMATE) if ESCALERA else {}"""

LINEA_IMPORT = "from xarm6_tasks.escalera_pinza3 import reset_escalones, reset_tomate_anillo_escalera  # 17-dic escalera"


def bloque_banda(ind):
    s = " " * ind
    return "\n".join([
        f"{s}if ESCALERA:  # 17-dic: 3 escalones cinematicos (altura sorteada en cada reinicio) en lugar de la banda",
        f"{s}    for _i, _nom in enumerate(ESC_NOMBRES):",
        f"{s}        _y0, _y1 = ESC_Y_BORDES[_i], ESC_Y_BORDES[_i + 1]",
        f"{s}        setattr(self.scene, _nom, RigidObjectCfg(",
        f"{s}            prim_path=\"{{ENV_REGEX_NS}}/\" + _nom.capitalize(),",
        f"{s}            init_state=RigidObjectCfg.InitialStateCfg(pos=(bx, 0.5 * (_y0 + _y1), BANDA_Z - ESC_ALTO / 2), rot=(0.0, 0.0, 0.0, 1.0)),",
        f"{s}            spawn=sim_utils.CuboidCfg(",
        f"{s}                size=(BANDA_X[1] - BANDA_X[0], _y1 - _y0, ESC_ALTO),",
        f"{s}                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),",
        f"{s}                mass_props=sim_utils.MassPropertiesCfg(mass=100.0),",
        f"{s}                collision_props=sim_utils.CollisionPropertiesCfg(),",
        f"{s}                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.30 + 0.12 * _i, 0.30 + 0.12 * _i, 0.32 + 0.12 * _i)),",
        f"{s}            ),",
        f"{s}        ))",
        f"{s}else:",
        f"{s}    {A_BANDA}",
    ])


def bloque_evento(ind):
    s = " " * ind
    return "\n".join([
        f"{s}if ESCALERA:  # 17-dic: reset_escalones va ANTES del evento del tomate",
        f"{s}    self.events.reset_escalones = EventTerm(func=reset_escalones, mode='reset', params=dict(_PARAMS_ESCALONES))",
        f"{s}    self.events.reset_tomate_anillo = EventTerm(func=reset_tomate_anillo_escalera, mode='reset', params={{'r_min': ANILLO_TOMATE[0], 'r_max': ANILLO_TOMATE[1], 'ang_deg': (ANILLO_TOMATE[2], ANILLO_TOMATE[3]), **_PARAMS_ESCALERA}})",
        f"{s}else:",
        f"{s}    {A_EVENTO}",
    ])


def indice_unico(lineas, ancla):
    idx = [i for i, l in enumerate(lineas) if l.strip() == ancla]
    if len(idx) != 1:
        print(f"ERROR: la ancla debe aparecer exactamente una vez y aparece {len(idx)}: {ancla[:90]}...")
        sys.exit(1)
    return idx[0]


def main(cfg_path=CFG, respaldo_dir=RESPALDO_DIR):
    with open(cfg_path, encoding="utf-8") as f:
        texto = f.read()
    if "ESCALERA" in texto:
        print("ERROR: el cfg ya contiene ESCALERA; el parche ya esta aplicado (o hay un cambio manual). No se toca nada.")
        sys.exit(1)
    lineas = texto.split("\n")
    i_par = indice_unico(lineas, A_PARAMS)
    i_imp = indice_unico(lineas, A_IMPORT)
    i_ban = indice_unico(lineas, A_BANDA)
    i_evt = indice_unico(lineas, A_EVENTO)
    ind_ban = len(lineas[i_ban]) - len(lineas[i_ban].lstrip())
    ind_evt = len(lineas[i_evt]) - len(lineas[i_evt].lstrip())
    # se aplican de abajo hacia arriba para no desplazar los indices
    cambios = sorted([
        (i_par, "despues", BLOQUE_CONSTANTES),
        (i_imp, "despues", LINEA_IMPORT),
        (i_ban, "reemplaza", bloque_banda(ind_ban)),
        (i_evt, "reemplaza", bloque_evento(ind_evt)),
    ], key=lambda c: -c[0])
    for i, modo, bloque in cambios:
        nuevas = bloque.split("\n")
        if modo == "despues":
            lineas[i + 1:i + 1] = nuevas
        else:
            lineas[i:i + 1] = nuevas
    nuevo = "\n".join(lineas)
    try:
        compile(nuevo, cfg_path, "exec")
    except SyntaxError as e:
        print(f"ERROR: el resultado no compila ({e}). No se escribe nada.")
        sys.exit(1)
    os.makedirs(respaldo_dir, exist_ok=True)
    respaldo = os.path.join(respaldo_dir, os.path.basename(cfg_path) + ".pre_escalera17dic")
    if os.path.exists(respaldo):
        print(f"ERROR: ya existe {respaldo}; no se sobrescribe. Muevelo o renombralo y repite.")
        sys.exit(1)
    shutil.copy2(cfg_path, respaldo)
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(nuevo)
    print(f"OK: parche aplicado a {cfg_path}")
    print(f"Respaldo: {respaldo}")
    print("Apagado por defecto; se activa con XARM_ESCALERA=1 (y XARM_ALTURAS=1).")


if __name__ == "__main__":
    main()
