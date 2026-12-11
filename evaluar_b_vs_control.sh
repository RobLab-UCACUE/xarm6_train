#!/bin/bash
# 8-dic: evalua (b) (peso -0,5; 2026-12-08_10-56-02) frente a su control sin (b) (2026-12-08_11-07-39), mismas semillas.
# Salidas en ~/xarm6_lab/salida_*_b_vs_control.txt. Tarda ~15 min. No pulsar Ctrl+C.
cd ~/xarm6_lab || exit 1
B=2026-12-08_10-56-02
K=2026-12-08_11-07-39
LOG=~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate
for n in 9300 9398; do for c in $B $K; do [ -f $LOG/$c/model_$n.pt ] || echo "FALTA $c/model_$n.pt"; done; done
M="$B/model_9398.pt $K/model_9398.pt"
echo "##### [K][R][A] (b)";      bash evaluar_corrida_pinza3.sh $B model_9300.pt model_9398.pt > salida_evaluar_b_b_vs_control.txt 2>&1
grep "^\[[KRA]\]" salida_evaluar_b_b_vs_control.txt
echo "##### [K][R][A] control";  bash evaluar_corrida_pinza3.sh $K model_9300.pt model_9398.pt > salida_evaluar_c_b_vs_control.txt 2>&1
grep "^\[[KRA]\]" salida_evaluar_c_b_vs_control.txt
echo "##### [P] cierres por zona"; ~/IsaacLab/isaaclab.sh -p diagnostico_pareja.py --headless --num_envs 64 --reps 2 --modelos $M > salida_pareja_b_vs_control.txt 2>&1
grep "\[P\]" salida_pareja_b_vs_control.txt
echo "##### [M] empuje del tomate"; ~/IsaacLab/isaaclab.sh -p diagnostico_empuje_tomate.py --headless --num_envs 64 --reps 2 --modelos $M > salida_empuje_b_vs_control.txt 2>&1
grep "\[M\]" salida_empuje_b_vs_control.txt
echo "##### [S] cambio con signo"; ~/IsaacLab/isaaclab.sh -p diagnostico_cambio_con_signo.py --headless --modelos $M > salida_cambio_con_signo_b_vs_control.txt 2>&1
grep "\[S\]" salida_cambio_con_signo_b_vs_control.txt
echo "##### [B] costo (b) medido"; ~/IsaacLab/isaaclab.sh -p diagnostico_costo_alineado_antes_de_bajar.py --headless --num_envs 64 --reps 2 --modelos $M > salida_costo_b_b_vs_control.txt 2>&1
grep "\[B\]" salida_costo_b_b_vs_control.txt
echo "##### [I] barrido de C (inclinacion absoluta)"; bash barrido_umbral_cierre.sh "0 8" $M > salida_barrido_umbral_b_vs_control.txt 2>&1
grep "\[U=" salida_barrido_umbral_b_vs_control.txt
grep -n "auto_incl_max_deg" ~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py | cut -c1-120
echo "##### fin"
