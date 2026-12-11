"""Curriculum propio: rampa lineal del peso de un termino de recompensa (modify_reward_weight de Isaac Lab solo salta de golpe)."""


def rampa_peso_recompensa(env, env_ids, term_name: str, peso_ini: float, peso_fin: float, paso_ini: int, paso_fin: int) -> float:
    """Peso lineal de peso_ini (paso_ini) a peso_fin (paso_fin) segun env.common_step_counter; devuelve el peso (se registra en TensorBoard)."""
    t = (env.common_step_counter - paso_ini) / max(paso_fin - paso_ini, 1)
    t = min(max(t, 0.0), 1.0)
    peso = peso_ini + (peso_fin - peso_ini) * t
    cfg = env.reward_manager.get_term_cfg(term_name)
    cfg.weight = peso
    env.reward_manager.set_term_cfg(term_name, cfg)
    return peso
