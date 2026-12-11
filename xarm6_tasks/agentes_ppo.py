"""Entrenador PPO (rsl_rl) del entorno Xarm6-Pinza3-Tomate-v0: hereda el de Lift con Franka.
17-nov: ruido inicial 0,5 (antes 1,0) y entropy_coef 0,001 (antes 0,006): con sigma ~1,3 el brazo vibraba
+-0,64 rad cada 20 ms y no podia sostener el agarre. Resto de valores copiados de LiftCubePPORunnerCfg."""
from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg import LiftCubePPORunnerCfg


@configclass
class Pinza3TomatePPORunnerCfg(LiftCubePPORunnerCfg):
    experiment_name = "xarm6_pinza3_tomate"
    max_iterations = 150
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),  # antes 1.0
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,  # antes 0.006
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-5,  # 25-nov: lr fijo (el adaptativo se pegaba a 1e-5 por la sigma de la muneca)
        schedule="fixed",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
