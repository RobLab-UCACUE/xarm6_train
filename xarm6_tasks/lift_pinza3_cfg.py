"""Entorno de levantar un tomate de la banda con el xArm6 + pinza v2 (estados, sin camara). v2.0: escena del laboratorio."""
import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.manager_based.manipulation.lift import mdp
from isaaclab_tasks.manager_based.manipulation.lift.lift_env_cfg import LiftEnvCfg, ObjectTableSceneCfg

from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip

from xarm6_tasks.acciones_pinza3 import AcoplePinza3Cfg
from xarm6_tasks.recompensas_pinza3 import cierre_cerca_tomate
from xarm6_tasks.recompensas_pinza3 import levantado_en_pinza, pinza_hacia_abajo, tomate_rueda  # etapa1b
from isaaclab.envs.mdp.rewards import is_terminated  # etapa1b (verificado en rewards.py:37)
from xarm6_tasks.recompensas_pinza3 import cierre_en_tomate, cierre_lejos, altura_en_pinza  # etapa1c
from xarm6_tasks.recompensas_pinza3 import pre_agarre  # B1+
from xarm6_tasks.recompensas_pinza3 import ee_a_punto_agarre  # 19-nov
from xarm6_tasks.recompensas_pinza3 import accion_muneca_l1, accion_muneca_golpe_l2, accion_muneca_en_pinza, accion_muneca_en_ascenso  # 23-nov
from xarm6_tasks.recompensas_pinza3 import accion_joint5_levantado  # 27-nov
from xarm6_tasks.eventos_pinza3 import empezar_en_previo, reset_tomate_anillo, empezar_sobre_tomate  # B1+
from xarm6_tasks.escalera_pinza3 import reset_escalones, reset_tomate_anillo_escalera  # 17-dic escalera
from isaaclab.managers import EventTermCfg as EventTerm  # B1+
from xarm6_tasks.accion_suave_cfg import JointPositionEMAActionCfg  # EMA (config separada)
from isaaclab.managers import CurriculumTermCfg as CurrTerm  # 23-nov
from xarm6_tasks.curriculos_pinza3 import rampa_peso_recompensa  # 23-nov
Q_AGARRE_T0 = {"joint1": 0.006937, "joint2": 0.465026, "joint3": -1.047459, "joint5": 0.582433, "placa_joint": 0.020, "dedo1_joint": -0.016, "dedo2_joint": -0.058, "dedo3_joint": -0.023}  # L4: cinematica_pinza3.json, tomate 0
Q_AGARRE_ABIERTA_T0 = {k: v for k, v in Q_AGARRE_T0.items() if k.startswith("joint")}  # L5 19-nov: brazo en agarre, pinza abierta
Q_PREVIO_T0 = {"joint1": 0.006937, "joint2": 0.256482, "joint3": -1.083933, "joint5": 0.827451}  # B1+: cinematica_pinza3.json, tomate 0

# --- Medidas del laboratorio (de escena_laboratorio_pinza3.py / Setup.step). Superficie de la mesa en z = 0.
ALTURA_BASE = 0.165
H_MESA, MESA, MESA_CENTRO_X = 0.020, (1.4, 1.4, 0.020), 0.1
BLOQUE = (0.198, 0.141)
BANDA_X, BANDA_Y, BANDA_Z = (0.252, 0.728), (-0.540, 0.548), 0.087  # 11-dic: tamano ORIGINAL (se habia ensanchado; el usuario prefiere la banda como antes)
PLATAFORMA_X, PLATAFORMA_Y = (0.0, 0.70), (-0.68, 0.68)  # 11-dic: apoyo del tomate a la altura de la banda, cubre r<=0,65 m y q1 +-90; va en 3 trozos alrededor de la banda
BANDEJA_X, BANDEJA_Y = -0.375, (0.30, 0.0, -0.30)
BANDEJA_T, BANDEJA_ALTO, BANDEJA_FONDO = 0.004, 0.030, 0.007  # espesor de pared: SUPUESTO
NEGRO, GRIS = (0.1, 0.1, 0.1), (0.55, 0.55, 0.58)

# --- Tomate (esfera rigida; masa y amortiguamiento provisionales)
R_TOMATE, MASA_TOMATE, AMORT_TOMATE = 0.035, 0.15, 8.0
TOMATE_POS = (0.5045, 0.0035)  # tomate 0 del CAD (rojo)
# rango de aparicion alrededor de TOMATE_POS (PROVISIONAL, falta comprobar el alcance con IK)
RANGO_TOMATE = {"x": (-0.05, 0.05), "y": (-0.15, 0.20), "z": (0.0, 0.0)}
import os as _os
_a = _os.environ.get('XARM_ANILLO')
ANILLO_TOMATE = tuple(float(v) for v in _a.split(',')) if _a else None  # 11-dic: 'r_min,r_max,ang_min,ang_max' (m, m, grados, grados); None = rectangulo de pose_range
INVERSO_PROB = float(_os.environ.get('XARM_INVERSO_PROB', '0'))  # 11-dic: fraccion de episodios que empiezan sobre el tomate; 0 = apagado

ALTURAS = _os.environ.get('XARM_ALTURAS', '0') == '1'  # 15-dic alturas: 1 = mesa plana + banda alta, el tomate se apoya en la banda o en la mesa segun donde caiga
TRASPASO = _os.environ.get('XARM_TRASPASO', '0') == '1'  # 16-dic: el traspaso verificado (tomate en pinza, alto, punta quieta) termina el episodio con exito; 0 = apagado
TRASPASO_BONO = float(_os.environ.get('XARM_TRASPASO_BONO', '50'))  # 16-dic: premio total de una sola vez al traspaso (PROVISIONAL, a calibrar)
COSTO_REABRIR = float(_os.environ.get('XARM_COSTO_REABRIR', '0'))  # 16-dic: costo por reapertura de la pinza antes del traspaso (PROVISIONAL, a calibrar); 0 = apagado
COSTO_CAMBIO_PINZA = float(_os.environ.get('XARM_COSTO_CAMBIO_PINZA', '0'))  # 16-dic: peso del costo (accion pinza - anterior)^2 (PROVISIONAL, a calibrar); 0 = apagado
MARGEN_BANDA = 0.06  # 15-dic alturas: m; PROVISIONAL (radio del tomate 0,035 + 2,5 cm de holgura para los dedos junto a la pared de la banda)
if ALTURAS and ANILLO_TOMATE is None:
    raise RuntimeError('XARM_ALTURAS=1 necesita XARM_ANILLO (el sector de anillo es lo que coloca el tomate)')
_PARAMS_ALTURAS = dict(banda_x=BANDA_X, banda_y=BANDA_Y, z_banda=BANDA_Z + R_TOMATE, z_mesa=R_TOMATE, margen=MARGEN_BANDA) if ALTURAS else {}
ESCALERA = _os.environ.get('XARM_ESCALERA', '0') == '1'  # 17-dic: 1 = 3 escalones de altura variable (sorteada en cada reinicio) en lugar de la banda; necesita XARM_ALTURAS=1
ESC_H_MIN, ESC_H_MAX = 0.06, 0.27  # m, cara superior de cada escalon; PROVISIONAL (aprobado por el usuario 17-dic; alcance del brazo sin verificar)
ESC_ALTO = 0.45  # m, alto de cada caja cinematica (la cara superior se coloca moviendo la caja)
ESC_DIF_MIN = 0.06  # m, diferencia minima entre escalones contiguos (17-dic, pedido del usuario)
ESC_NOMBRES = ('escalon0', 'escalon1', 'escalon2')
ESC_Y_BORDES = tuple(BANDA_Y[0] + (BANDA_Y[1] - BANDA_Y[0]) * _k / 3 for _k in range(4))  # 3 franjas iguales a lo largo de y dentro de la huella de la banda
if ESCALERA and not ALTURAS:
    raise RuntimeError('XARM_ESCALERA=1 necesita XARM_ALTURAS=1')
_PARAMS_ESCALONES = dict(h_min=ESC_H_MIN, h_max=ESC_H_MAX, alto=ESC_ALTO, nombres=ESC_NOMBRES, dif_min=ESC_DIF_MIN)
_PARAMS_ESCALERA = dict(x_rango=BANDA_X, y_bordes=ESC_Y_BORDES, r_tomate=R_TOMATE, margen=MARGEN_BANDA, z_banda_ref=BANDA_Z + R_TOMATE) if ESCALERA else {}

# --- Efector: altura de la punta en el marco de pinza3/base_link (PROVISIONAL; medir)
OFFSET_EFECTOR = 0.214

# --- Alturas respecto a la banda (z mundial = z local del entorno: los origenes de los entornos estan en z = 0)
Z_TOMATE_REPOSO = BANDA_Z + R_TOMATE  # 0,122 m: centro del tomate apoyado en la banda
LEVANTE_MIN = 0.04  # m sobre el reposo para contar como "levantado" (ELECCION, provisional)
ALTURA_LEVANTADO = Z_TOMATE_REPOSO + LEVANTE_MIN
EJE_PINZA = (0.0, 0.0, 1.0)  # etapa1b: eje local de la pinza en ee_frame. PROVISIONAL, medir con el guionizado
ALTURA_CAIDA = 0.06  # m: por debajo, el tomate ya no esta en la banda -> fin de episodio (solo etapa de levantar)
# Meta de levantamiento RELATIVA A LA BASE del robot (z base = 0,165): z mundial 0,215 a 0,285 (PROVISIONAL; alcance sin verificar)
META_X, META_Y, META_Z = (0.40, 0.60), (-0.15, 0.20), (0.05, 0.12)

USD = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2.usd")
ESFUERZO_X = 100.0  # decision v1.1 (11-nov) con la pinza vieja; REVERIFICAR con la pinza v2 (0,668 kg)
_RIGIDEZ = {"joint1": 4199.68, "joint2": 6550.37, "joint3": 5459.17, "joint4": 16218.14, "joint5": 559.41, "joint6": 119.07}
_AMORT = {"joint1": 1.680, "joint2": 2.620, "joint3": 2.184, "joint4": 6.487, "joint5": 0.224, "joint6": 0.048}
_ESFUERZO = {"joint1": 50.0, "joint2": 50.0, "joint3": 32.0, "joint4": 32.0, "joint5": 32.0, "joint6": 20.0}

PINZA3_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    articulation_root_prim_path="/root_joint",
    spawn=sim_utils.UsdFileCfg(usd_path=USD),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, ALTURA_BASE),
        joint_pos={"joint2": -0.505901, "joint3": -0.385387, "joint5": 0.891288},  # reposo; sin el patron ".*"
    ),
    actuators={
        "brazo": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-6]"],
            stiffness=_RIGIDEZ,
            damping=_AMORT,
            effort_limit_sim={n: v * ESFUERZO_X for n, v in _ESFUERZO.items()},
        ),
        "placa": ImplicitActuatorCfg(joint_names_expr=["placa_joint"], stiffness=None, damping=None),
        "dedos": ImplicitActuatorCfg(joint_names_expr=["dedo.*_joint"], stiffness=5.0, damping=0.1, effort_limit_sim=0.25),
    },
)


def _caja(nombre, tam, pos, color):
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + nombre,
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        spawn=sim_utils.CuboidCfg(
            size=tam,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        ),
    )


@configclass
class Pinza3EscenaCfg(ObjectTableSceneCfg):
    """Mesa propia (superficie en z = 0), bloque de la base y suelo a 0,9 m. Banda y bandejas se anaden en el entorno."""

    table: AssetBaseCfg = _caja("Mesa", MESA, (MESA_CENTRO_X, 0.0, -H_MESA / 2), (0.60, 0.43, 0.30))  # 24-nov: cafe con leche para distinguir el brazo (antes (0.85, 0.78, 0.65))
    base_block: AssetBaseCfg = _caja("BloqueBase", (*BLOQUE, ALTURA_BASE), (0.0, 0.0, ALTURA_BASE / 2), NEGRO)
    plane: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, -0.9]),
        spawn=sim_utils.GroundPlaneCfg(),
    )


@configclass
class Pinza3TomateEnvCfg(LiftEnvCfg):
    scene: Pinza3EscenaCfg = Pinza3EscenaCfg(num_envs=4096, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = PINZA3_CFG

        # Banda quieta y 3 bandejas (estaticas)
        bx, by = 0.5 * (BANDA_X[0] + BANDA_X[1]), 0.5 * (BANDA_Y[0] + BANDA_Y[1])
        if ESCALERA:  # 17-dic: 3 escalones cinematicos (altura sorteada en cada reinicio) en lugar de la banda
            for _i, _nom in enumerate(ESC_NOMBRES):
                _y0, _y1 = ESC_Y_BORDES[_i], ESC_Y_BORDES[_i + 1]
                setattr(self.scene, _nom, RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/" + _nom.capitalize(),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(bx, 0.5 * (_y0 + _y1), BANDA_Z - ESC_ALTO / 2), rot=(0.0, 0.0, 0.0, 1.0)),
                    spawn=sim_utils.CuboidCfg(
                        size=(BANDA_X[1] - BANDA_X[0], _y1 - _y0, ESC_ALTO),
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                        mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
                        collision_props=sim_utils.CollisionPropertiesCfg(),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.30 + 0.12 * _i, 0.30 + 0.12 * _i, 0.32 + 0.12 * _i)),
                    ),
                ))
        else:
            self.scene.banda = _caja("Banda", (BANDA_X[1] - BANDA_X[0], BANDA_Y[1] - BANDA_Y[0], BANDA_Z), (bx, by, BANDA_Z / 2), (0.3, 0.3, 0.32))
        # 11-dic: plataforma a la altura de la banda (color de la mesa), en 3 trozos que no se superponen con la banda
        trozos = (
            ("PlataformaA", (PLATAFORMA_X[0], BANDA_X[0]), PLATAFORMA_Y),
            ("PlataformaB", (BANDA_X[0], PLATAFORMA_X[1]), (PLATAFORMA_Y[0], BANDA_Y[0])),
            ("PlataformaC", (BANDA_X[0], PLATAFORMA_X[1]), (BANDA_Y[1], PLATAFORMA_Y[1])),
        )
        for nom, (x0, x1), (y0, y1) in (() if ALTURAS else trozos):  # 15-dic alturas: sin plataformas
            setattr(self.scene, nom.lower(), _caja(nom, (x1 - x0, y1 - y0, BANDA_Z), (0.5 * (x0 + x1), 0.5 * (y0 + y1), BANDA_Z / 2), (0.60, 0.43, 0.30)))
        for i, cy in enumerate(BANDEJA_Y):
            setattr(self.scene, f"bandeja{i}_fondo", _caja(f"Bandeja{i}_fondo", (0.25, 0.25, BANDEJA_FONDO), (BANDEJA_X, cy, BANDEJA_FONDO / 2), GRIS))
            zp = BANDEJA_ALTO / 2
            for j, s in enumerate((1, -1)):
                setattr(self.scene, f"bandeja{i}_pared_y{j}", _caja(f"Bandeja{i}_pared_y{j}", (0.25, BANDEJA_T, BANDEJA_ALTO), (BANDEJA_X, cy + s * (0.125 - BANDEJA_T / 2), zp), GRIS))
                setattr(self.scene, f"bandeja{i}_pared_x{j}", _caja(f"Bandeja{i}_pared_x{j}", (BANDEJA_T, 0.25 - 2 * BANDEJA_T, BANDEJA_ALTO), (BANDEJA_X + s * (0.125 - BANDEJA_T / 2), cy, zp), GRIS))

        # Acciones: brazo por posicion articular; pinza binaria con acople de dedos por codigo (negativa cierra)
        self.actions.arm_action = mdp.RelativeJointPositionActionCfg(  # 19-nov: accion relativa (antes EMA absoluta)
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            scale=0.025,  # rad por aplicacion; decimation 2 -> ~0,05 rad por paso con accion 1
            use_zero_offset=True,
        )
        _cierre = _os.environ.get('XARM_CIERRE', '')  # '' = comportamiento previo (XARM_SIN_L3); 'politica' | 'pestillo' | 'regla'
        _vel_placa = float(_os.environ.get('XARM_PLACA_VEL', '0'))  # m/s; 0 = apagado
        _dist = float(_os.environ.get("XARM_PESTILLO_DIST", "0"))  # m; 0 = sin compuerta del pestillo
        if _cierre == 'regla':
            self.actions.gripper_action = AcoplePinza3Cfg(asset_name="robot", auto_cierre=True, auto_incl_max_deg=0.0, auto_reabre=10.0, placa_vel_max=_vel_placa)
        elif _cierre in ('politica', 'pestillo'):
            self.actions.gripper_action = AcoplePinza3Cfg(asset_name="robot", auto_cierre=False, pestillo_politica=(_cierre == 'pestillo'), placa_vel_max=_vel_placa, pestillo_dist_max=_dist)
        else:
            self.actions.gripper_action = AcoplePinza3Cfg(asset_name="robot", auto_cierre=_os.environ.get('XARM_SIN_L3', '0') != '1', auto_incl_max_deg=8.0, placa_vel_max=_vel_placa)  # B1 andamio; B2: quitar auto_cierre

        # Meta relativa a la base del robot: rangos PROVISIONALES (ver META_*); body_name verificado (existe "base_link")
        self.commands.object_pose.body_name = "base_link"
        self.commands.object_pose.debug_vis = False
        self.commands.object_pose.ranges = mdp.UniformPoseCommandCfg.Ranges(
            pos_x=META_X, pos_y=META_Y, pos_z=META_Z,
            roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0),
        )
        # Fallo: joint4 fuera de +-pi (igual que la v1.1)
        self.terminations.joint4_giro = DoneTerm(
            func=mdp.joint_pos_out_of_manual_limit,
            params={"bounds": (-math.pi, math.pi), "asset_cfg": SceneEntityCfg("robot", joint_names=["joint4"])},
        )

        # Tomate (esfera rigida) sobre la banda; aparicion aleatoria alrededor de TOMATE_POS
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[TOMATE_POS[0], TOMATE_POS[1], BANDA_Z + R_TOMATE + 0.002], rot=[0, 0, 0, 1]),
            spawn=sim_utils.SphereCfg(
                radius=R_TOMATE,
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                    angular_damping=AMORT_TOMATE,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=MASA_TOMATE),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.1, 0.1)),
            ),
        )
        self.events.reset_object_position.params["pose_range"] = RANGO_TOMATE

        # Alturas de Lift (absolutas, mundo; VERIFICADO en rewards.py) referidas a la banda
        self.rewards.lifting_object.params["minimal_height"] = ALTURA_LEVANTADO
        self.rewards.object_goal_tracking.params["minimal_height"] = ALTURA_LEVANTADO
        self.rewards.object_goal_tracking_fine_grained.params["minimal_height"] = ALTURA_LEVANTADO
        self.terminations.object_dropping.params["minimum_height"] = ALTURA_CAIDA
        if ALTURAS:  # 15-dic alturas: caida relativa al reposo de cada tomate (sobre la mesa, el umbral absoluto 0,06 m terminaria el episodio en el paso 0)
            from xarm6_tasks.recompensas_pinza3 import tomate_cayo
            self.terminations.object_dropping = DoneTerm(func=tomate_cayo, params={"minimum_height": ALTURA_CAIDA, "caida_rel": Z_TOMATE_REPOSO - ALTURA_CAIDA})

        # Recompensas (v2.1): la senal de acercamiento era muy debil (peso 1) y no habia premio por agarrar.
        self.rewards.reaching_object.weight = 4.0  # antes 1.0
        self.rewards.reaching_object = RewTerm(func=ee_a_punto_agarre, weight=4.0, params={"std": 0.1, "dz_obj": 0.017})  # 19-nov: al punto de agarre
        self.rewards.agarre_tomate = RewTerm(func=cierre_cerca_tomate, weight=3.0, params={"std": 0.05})  # nuevo

        # Etapa 1 (2026-11-17): alcanzar, cerrar y levantar; sin objetivo de posicion ni curriculum
        self.rewards.object_goal_tracking.weight = 0.0  # etapa1 (original 16)
        self.rewards.object_goal_tracking_fine_grained.weight = 0.0  # etapa1 (original 5)
        self.curriculum.action_rate = None  # etapa1: el base sube la penalizacion x1000 a las ~417 it
        self.curriculum.joint_vel = None  # etapa1
        # etapa1b (17-nov): lifting solo con el tomate en la pinza; pinza vertical; no empujar; penalizar caida
        self.rewards.lifting_object = RewTerm(func=levantado_en_pinza, weight=15.0, params={"minimal_height": ALTURA_LEVANTADO})
        self.rewards.pinza_vertical = RewTerm(func=pinza_hacia_abajo, weight=4.0, params={"eje_local": EJE_PINZA, "potencia": 8.0})  # cos8 17-nov  # 25-nov: peso 1->4 (la inclinacion salia barata)
        self.rewards.tomate_rueda = RewTerm(func=tomate_rueda, weight=-2.0, params={"minimal_height": ALTURA_LEVANTADO})
        self.rewards.terminacion = RewTerm(func=is_terminated, weight=-50.0)
        # etapa1c (17-nov): flotaba cerrada a ~4 cm cobrando agarre; vibraba
        self.rewards.agarre_tomate = RewTerm(func=cierre_en_tomate, weight=3.0, params={"max_dist": 0.03})  # antes cierre_cerca_tomate std 0.05
        self.rewards.cierre_lejos = RewTerm(func=cierre_lejos, weight=-1.0, params={"min_dist": 0.06})
        self.rewards.altura_en_pinza = RewTerm(func=altura_en_pinza, weight=8.0, params={"z_reposo": Z_TOMATE_REPOSO, "levante": 0.08})  # 2-dic (B): levante en metros (antes LEVANTE_MIN); la recompensa crece hasta +levante
        self.rewards.action_rate.weight = -1e-3  # etapa1c (antes -1e-4)
        self.rewards.joint_vel.weight = -1e-3  # etapa1c (antes -1e-4)
        # B1+ (17-nov): ligas L1 (tomate fijo) y L2 (empezar sobre el tomate) + recompensa fina R
        self.events.reset_object_position.params["pose_range"] = {"x": (-0.025, 0.025), "y": (-0.04, 0.05), "z": (0.0, 0.0)}  # 24-nov: L1 quitada, ETAPA 2, ETAPA 1 (x +-1 cm, y +-1,5 cm)
        _cam = os.environ.get("CAMARA", "cerca")  # 24-nov: CAMARA=todos para ver los 4 entornos (solo afecta al video)
        if _cam == "todos":
            self.viewer.origin_type = "world"
            self.viewer.eye = (3.8, 3.8, 2.0)
            self.viewer.lookat = (0.3, 0.3, 0.0)
        else:
            self.viewer.origin_type = "world"
            self.viewer.env_index = 0
            self.viewer.eye = (2.55, -2.15, 1.2)  # estimacion, afinar mirando el video
            self.viewer.lookat = (1.55, -1.25, 0.3)
        self.events.empezar_en_previo = EventTerm(func=empezar_en_previo, mode="reset", params={"prob": 0.0, "q": Q_PREVIO_T0})  # 19-nov: L2 quitada (antes 0.5)  # L2
        self.rewards.pre_agarre = RewTerm(func=pre_agarre, weight=4.0, params={"dz_obj": 0.017, "std_xy": 0.015, "std_z": 0.015, "eje_local": EJE_PINZA, "potencia": 8.0})  # cos8 17-nov  # R
        self.rewards.tomate_rueda.weight = -0.5  # R (antes -2)
        self.rewards.terminacion.weight = -10.0  # R (antes -50)
        # L4 (17-nov): ~1/3 de episodios empieza en la pose de agarre (se ejecuta despues de empezar_en_previo)
        self.events.empezar_en_agarre_abierta = EventTerm(func=empezar_en_previo, mode="reset", params={"prob": 0.0, "q": Q_AGARRE_ABIERTA_T0})  # 19-nov: L5 quitada (antes 0.5)  # L5 19-nov: curriculo inverso
        self.events.empezar_en_agarre = EventTerm(func=empezar_en_previo, mode="reset", params={"prob": 0.0, "q": Q_AGARRE_T0, "cerrar": True})
        if ANILLO_TOMATE is not None:  # 11-dic: tomate en sector de anillo; va DESPUES de reset_object_position
            if ESCALERA:  # 17-dic: reset_escalones va ANTES del evento del tomate
                self.events.reset_escalones = EventTerm(func=reset_escalones, mode='reset', params=dict(_PARAMS_ESCALONES))
                self.events.reset_tomate_anillo = EventTerm(func=reset_tomate_anillo_escalera, mode='reset', params={'r_min': ANILLO_TOMATE[0], 'r_max': ANILLO_TOMATE[1], 'ang_deg': (ANILLO_TOMATE[2], ANILLO_TOMATE[3]), **_PARAMS_ESCALERA})
            else:
                self.events.reset_tomate_anillo = EventTerm(func=reset_tomate_anillo, mode='reset', params={'r_min': ANILLO_TOMATE[0], 'r_max': ANILLO_TOMATE[1], 'ang_deg': (ANILLO_TOMATE[2], ANILLO_TOMATE[3]), **_PARAMS_ALTURAS})
        if INVERSO_PROB > 0:  # 11-dic: curriculo inverso por posicion (arranca sobre el tomate); va DESPUES del anillo
            self.events.empezar_sobre_tomate = EventTerm(func=empezar_sobre_tomate, mode='reset', params={'prob': INVERSO_PROB, 'tabla': '~/xarm6_lab/xarm6_tasks/tabla_previo_pinza3.json'})
        self.rewards.action_rate.weight = -5e-3  # EMA: vuelve a -5e-3
        self.rewards.joint_vel.weight = -1e-3  # EMA: vuelve a -1e-3
        # 23-nov: peaje por camino recorrido (L1) en joint4/joint6; el peso sube con la rampa de abajo (reemplaza giro_muneca: joint_vel_l2, -0.01)
        self.rewards.muneca_camino = RewTerm(func=accion_muneca_l1, weight=-6.0, params={})  # 23-nov: camino con la accion; peso fijo -6
        self.curriculum.muneca_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_camino", "peso_ini": -6.0, "peso_fin": -6.0, "paso_ini": 0, "paso_fin": 7200})  # peso fijo -6 (23-nov, tras 4a rampa)
        self.rewards.muneca_golpe = RewTerm(func=accion_muneca_golpe_l2, weight=-60.0, params={})  # 23-nov: delta de accion; peso fijo -60
        self.curriculum.golpe_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_golpe", "peso_ini": -60.0, "peso_fin": -60.0, "paso_ini": 0, "paso_fin": 7200})  # fija en -60 (la 5a rampa ya termino)
        self.rewards.muneca_carga = RewTerm(func=accion_muneca_en_pinza, weight=-2.0, params={})  # 23-nov: camino de muneca SOLO con el tomate en la pinza
        self.curriculum.carga_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_carga", "peso_ini": -12.0, "peso_fin": -12.0, "paso_ini": 0, "paso_fin": 7200})  # fija en -12 (la 6a rampa ya termino)
        self.rewards.muneca_ascenso = RewTerm(func=accion_muneca_en_ascenso, weight=-25.0, params={"z_reposo": Z_TOMATE_REPOSO, "levante": LEVANTE_MIN})  # 23-nov: giro de muneca mientras el tomate sube
        self.curriculum.ascenso_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_ascenso", "peso_ini": -25.0, "peso_fin": -25.0, "paso_ini": 0, "paso_fin": 7200})  # 7a rampa: -5 -> -25 en 300 it
        self.rewards.muneca_joint5 = RewTerm(func=accion_joint5_levantado, weight=0.0, params={"z_reposo": Z_TOMATE_REPOSO, "h_ini": 0.07, "h_fin": 0.09})  # 27-nov: camino de joint5 con el tomate sujeto y levantado (rampa +7..+9 cm); peso fijo -12
        from xarm6_tasks.recompensas_pinza3 import aumento_inclinacion_sujeto  # 1-dic
        self.rewards.aumento_incl = RewTerm(func=aumento_inclinacion_sujeto, weight=-5.0, params={"eje_local": EJE_PINZA, "tol_deg": 1.0, "ancho_deg": 5.0, "tope": 3.0})  # 1-dic: costo por aumento de inclinacion desde el cierre (tomate sujeto)
        from xarm6_tasks.recompensas_pinza3 import desplazamiento_antes_agarre, alineacion_lateral_antes_agarre  # 4-dic (pareja)
        self.rewards.empuje_tomate = RewTerm(func=desplazamiento_antes_agarre, weight=-1.5, params={"tol": 0.005, "ancho": 0.02, "tope": 3.0})  # 4-dic: costo por mover el tomate antes del primer agarre
        self.rewards.alineacion_lateral = RewTerm(func=alineacion_lateral_antes_agarre, weight=2.0, params={"sigma": 0.025})  # 4-dic: premio por alinear la punta (y) con el tomate antes del primer agarre
        from xarm6_tasks.recompensas_pinza3 import bajar_sin_alinear_antes_agarre  # 8-dic (b)
        self.rewards.bajar_sin_alinear = RewTerm(func=bajar_sin_alinear_antes_agarre, weight=0.0, params={"tol": 0.01, "ancho": 0.02, "tope": 3.0, "h_ref": 0.05, "banda": 0.03})  # 8-dic (b): costo por tener la punta abajo sin estar alineada (y) antes del primer agarre
        from xarm6_tasks.recompensas_pinza3 import descenso_sujeto  # 2-dic (D)
        self.rewards.descenso_sujeto = RewTerm(func=descenso_sujeto, weight=0.0, params={"tol": 0.02, "ancho": 0.03, "tope": 3.0})  # 2-dic (D): costo suave por bajar el tomate desde su altura maxima mientras esta sujeto
        self.observations.policy.object_position.scale = 10.0  # 2-dic (A): amplifica la posicion del tomate (m) que ve la politica; checkpoints entrenados con f solo valen con el mismo f
        from xarm6_tasks.observaciones_pinza3 import object_position_con_error  # 9-dic
        self.observations.policy.object_position.func = object_position_con_error  # 9-dic: igual que la funcion base; suma error de posicion solo si XARM_ERR_*_CM > 0 (evaluacion)
        from xarm6_tasks.observaciones_pinza3 import objeto_menos_punta  # 3-dic (E)
        from isaaclab.managers import ObservationTermCfg as ObsTerm  # 3-dic (E)
        self.observations.policy.objeto_menos_punta = ObsTerm(func=objeto_menos_punta, params={"dz_obj": 0.017}, scale=(10, 40, 10))  # 3-dic (E): tomate (1,7 cm bajo su centro) menos punta, marco raiz; ULTIMO termino (columnas 37-39); checkpoints _ee3
        # self.actions.arm_action.alpha = 0.2  (desactivado 19-nov: accion relativa)  # EMA 17-nov tarde

        if TRASPASO:  # 16-dic: traspaso como fin de episodio. time_out=True => no cuenta como fallo (terminacion -10 solo castiga las no-time_out)
            from xarm6_tasks.traspaso_pinza3 import traspaso_listo, premio_traspaso
            self.terminations.traspaso_listo = DoneTerm(func=traspaso_listo, time_out=True)
            self.rewards.premio_traspaso = RewTerm(func=premio_traspaso, weight=TRASPASO_BONO)
        if COSTO_REABRIR > 0:  # 16-dic: costo por cada vez que la pinza vuelve a abrirse antes del traspaso (cierra-abre-cierra)
            from xarm6_tasks.traspaso_pinza3 import reabrir_pinza
            self.rewards.reabrir_pinza = RewTerm(func=reabrir_pinza, weight=-COSTO_REABRIR)
        if COSTO_CAMBIO_PINZA > 0:  # 16-dic: costo por cambio brusco de la orden de la pinza (cierra-abre repetido)
            from xarm6_tasks.traspaso_pinza3 import cambio_accion_pinza
            self.rewards.cambio_accion_pinza = RewTerm(func=cambio_accion_pinza, weight=-COSTO_CAMBIO_PINZA)

        # Marco del efector: punta de la pinza (PROVISIONAL; offset a medir)
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/world",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/pinza3/base_link",
                    name="end_effector",
                    offset=OffsetCfg(pos=[0.0, 0.0, OFFSET_EFECTOR]),
                ),
            ],
        )
