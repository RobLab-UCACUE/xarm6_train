"""Configuracion de la accion suave (EMA). Solo configuracion: la clase se nombra con texto
y Isaac Lab la importa despues de arrancar Isaac Sim (igual que hace v3 con {DIR})."""
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.manager_based.manipulation.lift import mdp


@configclass
class JointPositionEMAActionCfg(mdp.JointPositionActionCfg):
    """Igual que JointPositionActionCfg + alpha."""

    class_type: type | str = "{DIR}.accion_suave:JointPositionEMAAction"
    alpha: float = 0.2
