# codigo_gripper

Firmware y cliente del soft gripper (ESP32), entregados por el encargado del laboratorio el 17-dic-2026.
Es referencia para el trabajo sim-to-real: no se modifica aquí y no es parte del entrenamiento.

## Contenido
- `softgripper/firmware/softgripper_esp32/softgripper_esp32.ino`: firmware 1.2 (el vigente).
- `softgripper/gripper_control.py`: cliente USB-Serial (autodetección de puerto, heartbeat 0,5 s, calibración, benchmark).
- `softgripper/flash_esp32.sh`: carga del firmware con arduino-cli (`esp32:esp32:esp32`).
- `softgripper/firma_*.csv`: firmas de corriente del sensor MAX471.
- `softgripperok.ino` y `gripper_control.py` (en esta carpeta): versión anterior, reemplazada por la 1.2. No se comparó `gripper_control.py` byte a byte con el de `softgripper/`.

## Lo que importa para la simulación (leído en el código; no probado en el robot)
- Protocolo discreto por USB-Serial (`CMD:OPEN`, `CMD:CLOSE`, `CMD:POS:<0..100>`, `CMD:STOP`, ...): no admite cerrar y abrir cada 1-3 pasos de simulación.
- El movimiento es bloqueante: durante él solo se atienden `STOP` y `PING`; otras órdenes se descartan sin ACK.
- Lazo abierto, sin encoder: `pos_pct` cuenta pulsos enviados; solo hay corriente (MAX471) y corte por sobrecorriente a 2,5 A. No hay watchdog.
- Carrera útil de 925 pasos; cierre completo de unos 0,8 s según un cálculo con las constantes del firmware (no medido; `gripper_control.py benchmark --cycles 5` lo mide).
- Reposo tras HOME/CALIBRATE: 50 %.

Detalle y dudas abiertas: bitácora del 17-dic-2026 en el Project «Alejandr05 - Robótica».
