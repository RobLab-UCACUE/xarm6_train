"""Registro de entornos propios (sin imports pesados al principio)."""


def registrar():
    import gymnasium as gym

    base = gym.spec("Isaac-Cartpole-v0")
    gym.register(
        id="Xarm6-Prueba-Mecanismo-v0",
        entry_point=base.entry_point,
        kwargs=dict(base.kwargs),
        disable_env_checker=True,
    )
    gym.register(
        id="Xarm6-Lift-Cubo-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": "xarm6_tasks.lift_xarm6_cfg:Xarm6LiftEnvCfg"},
        disable_env_checker=True,
    )
    gym.register(
        id="Xarm6-Pinza3-Tomate-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={
            "env_cfg_entry_point": "xarm6_tasks.lift_pinza3_cfg:Pinza3TomateEnvCfg",
            "rsl_rl_cfg_entry_point": "xarm6_tasks.agentes_ppo:Pinza3TomatePPORunnerCfg",
        },
        disable_env_checker=True,
    )
    print("[xarm6_tasks] registrados Xarm6-Prueba-Mecanismo-v0, Xarm6-Lift-Cubo-v0 y Xarm6-Pinza3-Tomate-v0")
