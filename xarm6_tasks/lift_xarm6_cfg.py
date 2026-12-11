"""Entorno de levantar un cubo con el xArm6 (estados, sin camara). Clase hermana de FrankaCubeLiftEnvCfg."""
import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.manager_based.manipulation.lift import mdp
from isaaclab_tasks.manager_based.manipulation.lift.lift_env_cfg import LiftEnvCfg, ObjectTableSceneCfg

from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip

# Medidas del montaje real (usuario, 2026-11-11) y valores provisionales del cubo
ALTURA_BASE = 0.165  # plano de montaje sobre la superficie de la mesa (m)
BLOQUE_TAM_XY = (0.198, 0.141)  # orientacion supuesta
LADO_CUBO = 0.04  # provisional (agarre limpio probado de 2 a 7 cm)
MASA_CUBO = 0.05  # kg, provisional
CUBO_X = 0.35  # m, provisional
OFFSET_EFECTOR = 0.16  # m desde xarm_gripper_base_link al centro de un cubo de 4 cm agarrado (0,101 al punto medio de los marcos de los dedos + ~0,054 hasta el centro del cubo, medido el 10-nov)

XARM6_USD = f"{ISAAC_NUCLEUS_DIR}/Robots/Ufactory/xarm6/xarm6.usd"

XARM6_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    articulation_root_prim_path="/root_joint",
    spawn=sim_utils.UsdFileCfg(usd_path=XARM6_USD),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, ALTURA_BASE)),
    actuators={
        "todas": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None),
    },
)


@configclass
class Xarm6EscenaCfg(ObjectTableSceneCfg):
    """Escena con mesa propia (superficie en z = 0), bloque de la base y suelo a 0,9 m."""

    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, -0.025]),
        spawn=sim_utils.CuboidCfg(
            size=(1.4, 1.4, 0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.78, 0.65)),
        ),
    )

    base_block: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BloqueBase",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, ALTURA_BASE / 2]),
        spawn=sim_utils.CuboidCfg(
            size=(*BLOQUE_TAM_XY, ALTURA_BASE),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.1, 0.1)),
        ),
    )

    plane: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, -0.9]),
        spawn=sim_utils.GroundPlaneCfg(),
    )


@configclass
class Xarm6LiftEnvCfg(LiftEnvCfg):
    scene: Xarm6EscenaCfg = Xarm6EscenaCfg(num_envs=4096, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = XARM6_CFG

        # Acciones: brazo por posicion articular y pinza binaria sobre drive_joint (rad)
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            scale=0.5,
            use_default_offset=True,
        )
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["drive_joint"],
            open_command_expr={"drive_joint": 0.0},
            close_command_expr={"drive_joint": 0.85},
        )
        self.commands.object_pose.body_name = "xarm_gripper_base_link"
        self.commands.object_pose.debug_vis = False  # sin marcadores para esta prueba de escena
        # Meta mas cercana que la de Lift (decision 2026-11-11); pos relativa a la base del robot
        self.commands.object_pose.ranges = mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.25, 0.45), pos_y=(-0.2, 0.2), pos_z=(0.15, 0.35),
            roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0),
        )
        # Fallo: joint4 fuera de +-pi (giro del antebrazo visto con el cubo de 8 cm el 10-nov)
        self.terminations.joint4_giro = DoneTerm(
            func=mdp.joint_pos_out_of_manual_limit,
            params={"bounds": (-math.pi, math.pi), "asset_cfg": SceneEntityCfg("robot", joint_names=["joint4"])},
        )

        # Cubo propio (CuboidCfg), apoyado en la mesa
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[CUBO_X, 0.0, LADO_CUBO / 2 + 0.002], rot=[0, 0, 0, 1]),
            spawn=sim_utils.CuboidCfg(
                size=(LADO_CUBO, LADO_CUBO, LADO_CUBO),
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=MASA_CUBO),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.2, 0.2)),
            ),
        )

        # Marco del efector: centro aproximado de un cubo agarrado (decision 2026-11-11)
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/world",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/gripper/xarm_gripper_base_link",
                    name="end_effector",
                    offset=OffsetCfg(pos=[0.0, 0.0, OFFSET_EFECTOR]),
                ),
            ],
        )


# --- v1.1 (11-nov): actuadores explicitos. Ver claude/diagnostico-velocidad-articulaciones-entorno-xarm6-2026-11-11.md
# Con el limite de esfuerzo del USD el brazo se mueve ~10x mas lento de lo esperado; x100 lo arregla (x1000 es inestable).
ESFUERZO_X = 100.0
_RIGIDEZ = {"joint1": 4199.68, "joint2": 6550.37, "joint3": 5459.17, "joint4": 16218.14, "joint5": 559.41, "joint6": 119.07}
_AMORT = {"joint1": 1.680, "joint2": 2.620, "joint3": 2.184, "joint4": 6.487, "joint5": 0.224, "joint6": 0.048}
_ESFUERZO = {"joint1": 50.0, "joint2": 50.0, "joint3": 32.0, "joint4": 32.0, "joint5": 32.0, "joint6": 20.0}
XARM6_CFG.actuators = {
    "brazo": ImplicitActuatorCfg(
        joint_names_expr=["joint[1-6]"],
        stiffness=_RIGIDEZ,
        damping=_AMORT,
        effort_limit_sim={n: v * ESFUERZO_X for n, v in _ESFUERZO.items()},
    ),
    "pinza": ImplicitActuatorCfg(
        joint_names_expr=["drive_joint", ".*_knuckle_joint", ".*_finger_joint"],
        stiffness=None,
        damping=None,
    ),
}
