"""15-dic: alturas variables del tomate (mesa plana + banda alta). Interruptor XARM_ALTURAS=1 (apagado = comportamiento de siempre).
Parchea con copia .pre_alturas y asserts (cada ancla debe aparecer exactamente una vez). Primero comprueba TODO en memoria y solo
entonces escribe. Archivos (en ~/xarm6_lab/xarm6_tasks, o en la carpeta dada como primer argumento):
 - lift_pinza3_cfg.py: ALTURAS, MARGEN_BANDA, _PARAMS_ALTURAS, sin plataformas, evento con alturas, terminacion de caida relativa
 - eventos_pinza3.py: reset_tomate_anillo pone z segun banda/mesa y guarda el reposo de cada entorno (env._z0_tomate)
 - recompensas_pinza3.py: umbrales relativos al reposo de cada tomate (_umbral, _zrep) + terminacion tomate_cayo
Con XARM_ALTURAS apagado no cambia nada: sin env._z0_tomate las funciones usan los valores absolutos de siempre."""
import os
import py_compile
import sys

RAIZ = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/xarm6_lab/xarm6_tasks")
SUF = ".pre_alturas15dic"
MARCA = "15-dic alturas"


def leer(nombre):
    with open(os.path.join(RAIZ, nombre), encoding="utf-8") as f:
        return f.read()


def una_vez(s, ancla, nuevo, nombre):
    n = s.count(ancla)
    assert n == 1, f"{nombre}: el ancla aparece {n} veces (debe ser 1): {ancla[:70]!r}"
    return s.replace(ancla, nuevo)


# ------------------------------------------------------------------ lift_pinza3_cfg.py
def parche_cfg(s):
    n = "lift_pinza3_cfg.py"
    s = una_vez(
        s,
        "# --- Efector: altura de la punta en el marco",
        "ALTURAS = _os.environ.get('XARM_ALTURAS', '0') == '1'  # " + MARCA + ": 1 = mesa plana + banda alta, el tomate se apoya en la banda o en la mesa segun donde caiga\n"
        "MARGEN_BANDA = 0.06  # " + MARCA + ": m; PROVISIONAL (radio del tomate 0,035 + 2,5 cm de holgura para los dedos junto a la pared de la banda)\n"
        "if ALTURAS and ANILLO_TOMATE is None:\n"
        "    raise RuntimeError('XARM_ALTURAS=1 necesita XARM_ANILLO (el sector de anillo es lo que coloca el tomate)')\n"
        "_PARAMS_ALTURAS = dict(banda_x=BANDA_X, banda_y=BANDA_Y, z_banda=BANDA_Z + R_TOMATE, z_mesa=R_TOMATE, margen=MARGEN_BANDA) if ALTURAS else {}\n"
        "\n"
        "# --- Efector: altura de la punta en el marco",
        n,
    )
    s = una_vez(
        s,
        "for nom, (x0, x1), (y0, y1) in trozos:",
        "for nom, (x0, x1), (y0, y1) in (() if ALTURAS else trozos):  # " + MARCA + ": sin plataformas",
        n,
    )
    s = una_vez(
        s,
        "'ang_deg': (ANILLO_TOMATE[2], ANILLO_TOMATE[3])})",
        "'ang_deg': (ANILLO_TOMATE[2], ANILLO_TOMATE[3]), **_PARAMS_ALTURAS})",
        n,
    )
    s = una_vez(
        s,
        'self.terminations.object_dropping.params["minimum_height"] = ALTURA_CAIDA',
        'self.terminations.object_dropping.params["minimum_height"] = ALTURA_CAIDA\n'
        "        if ALTURAS:  # " + MARCA + ": caida relativa al reposo de cada tomate (sobre la mesa, el umbral absoluto 0,06 m terminaria el episodio en el paso 0)\n"
        "            from xarm6_tasks.recompensas_pinza3 import tomate_cayo\n"
        '            self.terminations.object_dropping = DoneTerm(func=tomate_cayo, params={"minimum_height": ALTURA_CAIDA, "caida_rel": Z_TOMATE_REPOSO - ALTURA_CAIDA})',
        n,
    )
    return s


# ------------------------------------------------------------------ eventos_pinza3.py
NUEVO_EVENTO = '''def reset_tomate_anillo(env, env_ids: torch.Tensor, r_min: float, r_max: float, ang_deg, asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
                       banda_x=None, banda_y=None, z_banda=None, z_mesa=None, margen: float = 0.06):
    """11-dic: coloca el tomate en un sector de anillo (radio y angulo respecto a la base) en vez del rectangulo de pose_range.
    Debe ir DESPUES de reset_object_position (que deja velocidad por defecto); aqui solo se sobrescribe la pose.
    Sin banda_x (por defecto): conserva la altura por defecto (sobre la banda) y suma el origen del entorno, como siempre.
    15-dic alturas (XARM_ALTURAS=1, con banda_x/banda_y/z_banda/z_mesa): el tomate se apoya en la banda si su centro cae dentro de la banda
    recortada en `margen`, y en la mesa si cae fuera de la banda ensanchada en `margen`; la franja intermedia se vuelve a sortear.
    Guarda en env._z0_tomate la z de reposo (centro, apoyado) de cada entorno y en env._z_banda_ref la de la banda."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    pose = asset.data.default_root_pose.torch[env_ids].clone()
    x, y = muestrear_anillo(len(env_ids), r_min, r_max, ang_deg, pose.device)
    org = env.scene.env_origins[env_ids]
    if banda_x is None:
        pose[:, 2] = pose[:, 2] + org[:, 2]
    else:
        def clasifica(xx, yy):
            dentro = (xx > banda_x[0] + margen) & (xx < banda_x[1] - margen) & (yy > banda_y[0] + margen) & (yy < banda_y[1] - margen)
            fuera = (xx < banda_x[0] - margen) | (xx > banda_x[1] + margen) | (yy < banda_y[0] - margen) | (yy > banda_y[1] + margen)
            return dentro, fuera

        dentro, fuera = clasifica(x, y)
        for _ in range(50):
            mal = ~(dentro | fuera)
            if not bool(mal.any()):
                break
            xn, yn = muestrear_anillo(int(mal.sum()), r_min, r_max, ang_deg, pose.device)
            x[mal] = xn
            y[mal] = yn
            dentro, fuera = clasifica(x, y)
        z_rep = torch.where(dentro, torch.full_like(x, z_banda), torch.full_like(x, z_mesa))  # lo que quedara en la franja tras 50 intentos cuenta como mesa
        pose[:, 2] = z_rep + 0.002 + org[:, 2]  # nace 2 mm sobre su apoyo, como el tomate sobre la banda
        if not hasattr(env, "_z0_tomate"):
            env._z0_tomate = torch.full((env.num_envs,), float(z_banda), device=env.device)
        env._z0_tomate[env_ids] = z_rep
        env._z_banda_ref = float(z_banda)
    pose[:, 0] = org[:, 0] + x
    pose[:, 1] = org[:, 1] + y
    if not hasattr(env, "_tomate_xy"):
        env._tomate_xy = torch.zeros(env.num_envs, 2, device=env.device)
    env._tomate_xy[env_ids, 0] = x
    env._tomate_xy[env_ids, 1] = y
    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)


'''


def parche_eventos(s):
    n = "eventos_pinza3.py"
    a, b = "def reset_tomate_anillo(", "def empezar_sobre_tomate("
    assert s.count(a) == 1 and s.count(b) == 1, f"{n}: no encuentro una sola vez las funciones ancla"
    i0, i1 = s.index(a), s.index(b)
    assert i0 < i1, f"{n}: orden inesperado de las funciones"
    return s[:i0] + NUEVO_EVENTO + s[i1:]


# ------------------------------------------------------------------ recompensas_pinza3.py
AYUDAS = '''# ---------------- ''' + MARCA + ''' (XARM_ALTURAS): umbrales relativos al reposo de cada tomate ----------------
def _zrep(env, z_default):
    """z de reposo del tomate de cada entorno: la que guarda reset_tomate_anillo con XARM_ALTURAS=1 (env._z0_tomate) o, si no existe, la fija de siempre."""
    z0 = getattr(env, "_z0_tomate", None)
    return z_default if z0 is None else z0


def _umbral(env, minimal_height):
    """Umbral absoluto -> relativo al reposo de cada tomate, con el mismo desfase que sobre la banda (minimal_height - z de reposo en la banda)."""
    z0 = getattr(env, "_z0_tomate", None)
    return minimal_height if z0 is None else z0 + (minimal_height - env._z_banda_ref)


'''

TERMINACION = '''

# ---------------- ''' + MARCA + ''' (XARM_ALTURAS): terminacion por caida relativa ----------------
def tomate_cayo(env, minimum_height: float, caida_rel: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """Con alturas variables: z < reposo de ese tomate - caida_rel. Sin ellas (no hay env._z0_tomate): z < minimum_height, igual que root_height_below_minimum."""
    z = _tensor(env.scene[asset_cfg.name].data.root_pos_w)[:, 2]
    z0 = getattr(env, "_z0_tomate", None)
    return z < (minimum_height if z0 is None else z0 - caida_rel)
'''


def parche_recompensas(s):
    n = "recompensas_pinza3.py"
    s = una_vez(s, "def levantado_en_pinza(", AYUDAS + "def levantado_en_pinza(", n)
    s = una_vez(
        s,
        "ok = (z > minimal_height) & (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) < max_dist) & (_cierre(env, robot_cfg) > cierre_min)",
        "ok = (z > _umbral(env, minimal_height)) & (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) < max_dist) & (_cierre(env, robot_cfg) > cierre_min)",
        n,
    )
    s = una_vez(
        s,
        "return torch.where(z < minimal_height, vxy, torch.zeros_like(vxy))",
        "return torch.where(z < _umbral(env, minimal_height), vxy, torch.zeros_like(vxy))",
        n,
    )
    s = una_vez(
        s,
        "return torch.clamp((z - z_reposo) / levante, 0.0, 1.0) * en_pinza.float()",
        "return torch.clamp((z - _zrep(env, z_reposo)) / levante, 0.0, 1.0) * en_pinza.float()",
        n,
    )
    s = una_vez(
        s,
        "f = torch.clamp((z - z_reposo - h_ini) / (h_fin - h_ini), 0.0, 1.0)",
        "f = torch.clamp((z - _zrep(env, z_reposo) - h_ini) / (h_fin - h_ini), 0.0, 1.0)",
        n,
    )
    if not s.endswith("\n"):
        s += "\n"
    return s + TERMINACION


def main():
    plan = (
        ("lift_pinza3_cfg.py", parche_cfg),
        ("eventos_pinza3.py", parche_eventos),
        ("recompensas_pinza3.py", parche_recompensas),
    )
    nuevos = {}
    for nombre, f in plan:
        ruta = os.path.join(RAIZ, nombre)
        assert os.path.exists(ruta), f"no existe {ruta}"
        assert not os.path.exists(ruta + SUF), f"ya existe {ruta + SUF}: el parche ya se aplico (no se repite)"
        s = leer(nombre)
        assert MARCA not in s, f"{nombre} ya contiene la marca '{MARCA}'"
        nuevos[nombre] = f(s)
    # todo comprobado en memoria: ahora si, copias y escritura
    for nombre, _ in plan:
        ruta = os.path.join(RAIZ, nombre)
        with open(ruta, encoding="utf-8") as f:
            original = f.read()
        with open(ruta + SUF, "w", encoding="utf-8") as f:
            f.write(original)
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(nuevos[nombre])
        py_compile.compile(ruta, doraise=True)
        print(f"OK {nombre} (copia: {nombre}{SUF}, compila)")
    print("parche_alturas: listo. Con XARM_ALTURAS apagado el comportamiento no cambia.")


main()
