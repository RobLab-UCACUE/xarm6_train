# xarm6_train

Entrenamiento por refuerzo (PPO, rsl_rl) de un xArm6 con la pinza "Pinza3" para levantar un tomate, en Isaac Lab. Tarea registrada: `Xarm6-Pinza3-Tomate-v0`.

## Objetivo
Que el xArm6 con la Pinza3 agarre un tomate de cualquier posición del anillo (radio 0,376–0,65 m, ±85° respecto al frente del robot) y de cualquier altura, lo lleve a una bandeja y lo suelte allí. Se divide en dos políticas con un traspaso verificado:
1. **Política 1: agarrar y levantar (hecha, provisional).** El episodio termina con éxito cuando se cumple el *traspaso*: durante 10 pasos seguidos el tomate está en la pinza (placa cerrada; a menos de 3 cm en el plano y 5 cm en altura de la punta), a más de 8 cm sobre su reposo, la punta se mueve menos de 0,1 cm por paso, placa y dedos estables y sin deslizamiento (menos de 0,5 cm). Todos los umbrales son provisionales. Criterio de éxito: al menos 95 % de episodios con traspaso en 128 episodios, con semillas distintas a las de entrenamiento.
2. **Política 2: llevar y soltar (pendiente, sin implementar).** Llevar el tomate a la bandeja extrema derecha de la escena (`bandeja0`: centro x −0,375 m, y +0,30 m; 25 × 25 cm; paredes de 3 cm; detrás del robot, a unos 141° del frente) y soltarlo. El criterio de éxito no está definido; se medirá con una métrica propia, porque la `success_rate` del comando de pose compara la meta con el cuerpo del robot, no con el tomate, y siempre vale 0.

Plan por etapas: quitar el cierre automático (L3), escalera en lugar de la banda, tamaños de tomate variables, cámara (módulo de visión aparte) y política 2.

## Entorno
- Isaac Lab v3.0.0-beta2, Isaac Sim 6.0.0 (Kubuntu, RTX 3050 4 GB). Se ejecuta con `~/IsaacLab/isaaclab.sh -p`.
- Código de la tarea en `xarm6_tasks/`; modelos 3D de la pinza (USD/STL) en `assets/`.

## Uso (desde esta carpeta)
- Entrenar: `bash ./entrenar_semilla.sh <semilla> <iteraciones> <carpeta> <model_N.pt>`
- Evaluar un checkpoint: `bash ./evaluacion/evaluar_modelo_suelto.sh <etiqueta> <corrida/model_N.pt>`
- Con otra base de semilla: `bash ./evaluacion/evaluar_modelo_suelto_semilla.sh <etiqueta> <corrida/model_N.pt> <base>`
- Con error de posición del tomate en las observaciones: `bash ./evaluacion/evaluar_error_posicion.sh <etiqueta> <corrida/model_N.pt> <vibracion_cm> <desfase_cm> <base>`
- Ver en Newton: `bash ./visualizar_iteracion_newton.sh <carpeta> <model_N.pt>`
- Etapas con alturas (16-dic): `XARM_ALTURAS=1 bash ./etapa.sh entrenar completa 0 <carpeta> <model_N.pt> <iteraciones>` (reanuda; las iteraciones son adicionales) y `XARM_ALTURAS=1 bash ./etapa.sh evaluar completa <etiqueta> <corrida/model_N.pt> [semilla]`.
- Traspaso como fin de episodio: añadir `XARM_TRASPASO=1` (y `XARM_TRASPASO_BONO=<premio>`, 50 por defecto) SOLO al entrenar; no usarlo al evaluar ni al diagnosticar.
- Diagnóstico del traspaso: `bash ./diagnostico/diagnostico_traspaso.sh <corrida/model_N.pt> [semilla] [opciones]` y `bash ./herramientas/estados/generar_estados.sh <corrida/model_N.pt>` (guarda los estados en `estados_traspaso/`).
Los checkpoints se leen de `~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/`; los de `checkpoints/` se copian allí para usarlos.

## Contenido
- `resultados/`: salidas de las evaluaciones (`salida_*.txt`, 128 episodios por evaluación); los scripts `evaluar_*` escriben aquí.
- `herramientas/`: scripts de una sola vez que nadie más llama: `assets_y_escena/` (crear la pinza, escenas, lectura de USD), `pruebas_iniciales/` (pruebas de agarre y de entorno) y `checkpoints/` (crear, editar o inspeccionar checkpoints). Nota: `grabar_vistas.sh` usa `~/timelapse_v2.sh`, que no está en este repositorio.
- `historial/`: `parches/` (ya aplicados), `backups/` (copias `.pre_*`) y `experimentos/` (scripts de un experimento antiguo; `pareja_reactivar.sh` y `control_sin_pareja_activar.sh` pisan el cfg: no usar sin revisar), solo como registro.
- En la raíz quedan solo `entrenar.sh`, `entrenar_semilla.sh`, `etapa.sh`, `tabla_resultados_entrenamiento.sh`, `tabla_tensorboard.py` y `visualizar_iteracion_newton.sh`.
- `imitacion/`: recoger datos de la guía de q1, editar el actor y los datos usados (`datos_guia_q1_ronda1.pt`).
- `evaluacion/`: scripts `evaluar_*`, el barrido de umbral de cierre y `aplicar_cierre_con_inclinacion.py`.
- `diagnostico/`: los `diagnostico_*` que llaman los scripts de evaluación (o se lanzan a mano con `PYTHONPATH=$HOME/xarm6_lab`), y los del traspaso (`diagnostico_traspaso.sh`, `diagnostico_titubeo.sh`).
- `estados_traspaso/`: estados reales de traspaso guardados por `generar_estados.sh` (archivos `.pt`).
- `checkpoints/`: política editada + PPO (`2026-12-09_08-30-10`), su control sin editar (`2026-12-09_09-35-47`) y los puntos de partida (`2026-12-08_11-07-39`).

## Estado (16-dic-2026)
Trabajo en curso; solo simulación, una sola corrida de entrenamiento, no probado en el robot real.
- Política 1: `2026-12-16_11-03-19/model_15389.pt` (viene de `2026-12-15_12-27-00/model_13591.pt` + 300 it + 1500 it con el traspaso como fin de episodio). Levantados 127/128 (semillas 3000/3001) y 128/128 (4000/4001); traspaso en 501/512 episodios (semillas 5000–5007), mediana en el paso 44; deriva de joint1 hasta el traspaso: 0 de 501 estados con giro mayor de 20°.
- Observación abierta: la inclinación de la pinza en el traspaso tiene mediana 12° (p10 8°, p90 17,5°), frente a 4,7° al cierre; en la evaluación de 240 pasos sin terminación, 110 de 127 episodios se tuercen. Visto en Newton por el usuario sin objeciones; no se midió su efecto en la política 2.
- Escena: mesa plana con banda alta (aún no hay escalera); un solo tamaño de tomate; el cierre automático L3 (cierra solo con inclinación menor de 8°) sigue activo; la política no decide cuándo soltar.

## Estado anterior (11-dic-2026, política editada; solo como registro)
Trabajo en curso; solo simulación, una sola semilla de entrenamiento, no probado en el robot real.
Observaciones abiertas, para quien ayude con el análisis:
- Tras agarrar, el brazo deriva lentamente en un solo sentido (j3 y j5 compensándose, sin inclinar el tomate); es unas 3 veces mayor en la política editada que en el control. Sin corregir ni explicar la causa.
- La política es sensible a un desfase fijo del tomate en la entrada (≈1 cm ya baja los que sujetan) y poco a la vibración de 1 cm.
- Con desfase fijo, el control sin editar aguanta mejor que la política editada (con 1 cm levantan 110 contra 94 de 128), pero a error 0 el control empuja el tomate en dy<−1,5. Una sola semilla de entrenamiento.
