# xarm6_train

Entrenamiento por refuerzo (PPO, rsl_rl) de un xArm6 con la pinza "Pinza3" para levantar un tomate, en Isaac Lab. Tarea registrada: `Xarm6-Pinza3-Tomate-v0`.

## Entorno
- Isaac Lab v3.0.0-beta2, Isaac Sim 6.0.0 (Kubuntu, RTX 3050 4 GB). Se ejecuta con `~/IsaacLab/isaaclab.sh -p`.
- Código de la tarea en `xarm6_tasks/`; modelos 3D de la pinza (USD/STL) en `assets/`.

## Uso (desde esta carpeta)
- Entrenar: `bash ./entrenar_semilla.sh <semilla> <iteraciones> <carpeta> <model_N.pt>`
- Evaluar un checkpoint: `bash ./evaluacion/evaluar_modelo_suelto.sh <etiqueta> <corrida/model_N.pt>`
- Con otra base de semilla: `bash ./evaluacion/evaluar_modelo_suelto_semilla.sh <etiqueta> <corrida/model_N.pt> <base>`
- Con error de posición del tomate en las observaciones: `bash ./evaluacion/evaluar_error_posicion.sh <etiqueta> <corrida/model_N.pt> <vibracion_cm> <desfase_cm> <base>`
- Ver en Newton: `bash ./visualizar_iteracion_newton.sh <carpeta> <model_N.pt>`
Los checkpoints se leen de `~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/`; los de `checkpoints/` se copian allí para usarlos.

## Contenido
- `resultados/`: salidas de las evaluaciones (`salida_*.txt`, 128 episodios por evaluación); los scripts `evaluar_*` escriben aquí.
- `herramientas/`: scripts de una sola vez que nadie más llama: `assets_y_escena/` (crear la pinza, escenas, lectura de USD), `pruebas_iniciales/` (pruebas de agarre y de entorno) y `checkpoints/` (crear, editar o inspeccionar checkpoints). Nota: `grabar_vistas.sh` usa `~/timelapse_v2.sh`, que no está en este repositorio.
- `historial/`: `parches/` (ya aplicados), `backups/` (copias `.pre_*`) y `experimentos/` (scripts de un experimento antiguo; `pareja_reactivar.sh` y `control_sin_pareja_activar.sh` pisan el cfg: no usar sin revisar), solo como registro.
- En la raíz quedan solo `entrenar.sh`, `entrenar_semilla.sh`, `tabla_resultados_entrenamiento.sh`, `tabla_tensorboard.py` y `visualizar_iteracion_newton.sh`.
- `imitacion/`: recoger datos de la guía de q1, editar el actor y los datos usados (`datos_guia_q1_ronda1.pt`).
- `evaluacion/`: scripts `evaluar_*`, el barrido de umbral de cierre y `aplicar_cierre_con_inclinacion.py`.
- `diagnostico/`: los `diagnostico_*` que llaman los scripts de evaluación (o se lanzan a mano con `PYTHONPATH=$HOME/xarm6_lab`).
- `checkpoints/`: política editada + PPO (`2026-12-09_08-30-10`), su control sin editar (`2026-12-09_09-35-47`) y los puntos de partida (`2026-12-08_11-07-39`).

## Estado (11-dic-2026)
Trabajo en curso; solo simulación, una sola semilla de entrenamiento, no probado en el robot real.
Observaciones abiertas, para quien ayude con el análisis:
- Tras agarrar, el brazo deriva lentamente en un solo sentido (j3 y j5 compensándose, sin inclinar el tomate); es unas 3 veces mayor en la política editada que en el control. Sin corregir ni explicar la causa.
- La política es sensible a un desfase fijo del tomate en la entrada (≈1 cm ya baja los que sujetan) y poco a la vibración de 1 cm.
- Con desfase fijo, el control sin editar aguanta mejor que la política editada (con 1 cm levantan 110 contra 94 de 128), pero a error 0 el control empuja el tomate en dy<−1,5. Una sola semilla de entrenamiento.
