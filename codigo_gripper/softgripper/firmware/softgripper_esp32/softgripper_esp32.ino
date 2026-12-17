#include <Arduino.h>
#include <math.h>
#include <stdlib.h>

// ==========================================
// Pines y configuracion de hardware (ESP32 + TB6600 + MAX471)
// Convencion fisica del gripper:
//   - ANTIHORARIO (CCW) = ABRIR  (pos_pct -> 0%, steps -> 0)
//   - HORARIO     (CW)  = CERRAR (pos_pct -> 100%, steps -> steps_max_utiles)
// ==========================================
constexpr int STEP_PIN = 25;     // Hacia conversor 3.3V->5V -> PUL+ (TB6600)
constexpr int DIR_PIN = 26;      // Hacia conversor 3.3V->5V -> DIR+ (TB6600)
constexpr int ENABLE_PIN = 27;   // Hacia conversor 3.3V->5V -> ENA+ (TB6600)
constexpr int LED_PIN = 2;
constexpr int CURRENT_PIN = 32;  // Pin ADC1 obligatorio (GPIO 32..35; nunca ADC2)

// Polaridad de direccion validada fisicamente (false: LOW=abrir/antihorario, HIGH=cerrar/horario)
constexpr bool DEFAULT_INVERT_DIR = false;

// Opcion Caso B (Seccion 4.3.1): microswitch final de carrera NC en extremo abierto
constexpr bool USE_LIMIT_SWITCH = false;
constexpr int LIMIT_SWITCH_PIN = 33;          // NC con INPUT_PULLUP (HIGH = activado)
constexpr unsigned long LIMIT_DEBOUNCE_MS = 10;

// ==========================================
// Parametros mecanicos y de temporizacion
// ==========================================
constexpr int DEFAULT_STEPS_MAX_UTILES = 925; // Medido en banco (~926-929); se actualiza tras CMD:CALIBRATE
constexpr int DEFAULT_HOME_PARK_PCT = 50;     // Posicion de reposo (Home) al terminar HOME / CALIBRATE (%)
constexpr int MIN_VALID_STROKE_STEPS = 100;   // Carrera minima valida en calibracion 2 extremos
constexpr int HOME_MAX_STEPS = 2000;          // Maximo de pasos permitidos en busqueda de tope
constexpr int HOME_RELEASE_STEPS = 25;        // Liberacion de tension mecanica tras detectar tope
constexpr unsigned long HOME_TIMEOUT_MS = 3000;

constexpr unsigned int PULSE_HIGH_US = 12;          // >= 10 us requerido por optoacopladores TB6600
constexpr unsigned int DIR_SETUP_US = 20;           // Tiempo de estabilizacion DIR antes de PUL
constexpr unsigned int MIN_STEP_PERIOD_US = 850;    // ~1176 pasos/s (periodo completo)
constexpr unsigned int START_STEP_PERIOD_US = 1500; // ~667 pasos/s inicio/fin de rampa trapezoidal
constexpr unsigned int HOME_STEP_PERIOD_US = 800;   // 1250 pasos/s: V_libre ~700 mA, V_tope ~995 mA (Caso A limpio!)
constexpr unsigned int TEST_STEP_PERIOD_US = 800;   // 1250 pasos/s por defecto en prueba de firma
constexpr int RAMP_STEPS = 40;
constexpr int JOG_MAX_DELTA = 500;

// ==========================================
// Calibracion MAX471 / deteccion de tope Caso A (medido en banco @ 800 us/paso)
// V_libre = 735 mV (~696 mA), ruido = +-55 mV, V_tope = 1052 mV (~995 mA) -> salto +317 mV
// Umbral recomendado (Seccion 4.3.1: V_libre + 60% salto) = ~880-900 mA durante 30 ms
// ==========================================
constexpr float CURRENT_SLOPE = 0.9452f;
constexpr float CURRENT_OFFSET = 1.0544f;
constexpr float DEFAULT_HOME_DELTA_MA = 180.0f;       // Salto adaptativo si home_stop_current_ma == 0
constexpr float DEFAULT_HOME_STOP_CURRENT_MA = 900.0f;// Umbral fijo Caso A calibrado en banco (> 785 mA libre, < 995 mA tope)
constexpr float OVERCURRENT_LIMIT_MA = 2500.0f;       // Corte de emergencia (> 2.5 A, Seccion 4.3)
constexpr unsigned long HOME_STARTUP_IGNORE_MS = 60;  // Ignorar transitorio inicial de arranque
constexpr unsigned long BASELINE_END_MS = 220;        // Ventana de medicion base si se usa modo adaptativo
constexpr unsigned long HOME_CONFIRM_MS = 30;         // Mantener umbral 30 ms consecutivos (Seccion 4.3.1: 30-50 ms)

// Tiempos de protocolo y telemetria
constexpr unsigned long SERIAL_BAUD = 115200;
constexpr unsigned long TELEMETRY_PERIOD_MS = 50;     // 20 Hz (Seccion 4.4)
constexpr unsigned long CURRENT_SAMPLE_MS = 2;        // 16 muestras * 2 ms = ventana de 32 ms
constexpr size_t MAX_RX_LINE_LEN = 64;

// ==========================================
// Estados y codigos de error (Seccion 4.4)
// ==========================================
enum GripperState {
  STATE_UNCALIBRATED,
  STATE_HOMING,
  STATE_OPEN,
  STATE_CLOSING,
  STATE_CLOSED,
  STATE_OPENING,
  STATE_FAULT
};

enum ErrorCode {
  ERR_NONE = 0,
  ERR_HOME_TIMEOUT = 1,
  ERR_OVERCURRENT = 2,
  ERR_INVALID_CMD = 3,
  ERR_NOT_CALIBRATED = 4
};

struct EndstopResult {
  bool hit;
  int steps_moved;
  float base_ma;
  float peak_ma;
};

GripperState current_state = STATE_UNCALIBRATED;
ErrorCode last_error = ERR_NONE;

long current_steps = 0;
int steps_max_utiles = DEFAULT_STEPS_MAX_UTILES;
float home_delta_ma = DEFAULT_HOME_DELTA_MA;
float home_stop_current_ma = DEFAULT_HOME_STOP_CURRENT_MA;
bool invert_dir = DEFAULT_INVERT_DIR;
bool is_calibrated = false;
bool stop_requested = false;
bool driver_enabled = true;

// Filtro de media movil para corriente (16 muestras)
constexpr int FILTER_SAMPLES = 16;
float current_samples_ma[FILTER_SAMPLES] = {0.0f};
float current_samples_mv[FILTER_SAMPLES] = {0.0f};
int sample_idx = 0;
int sample_count = 0;
float filtered_current_ma = 0.0f;
float filtered_voltage_mv = 0.0f;

unsigned long last_telemetry_ms = 0;
unsigned long last_current_sample_ms = 0;
unsigned long last_ping_ms = 0;
String serial_rx_buffer = "";

// ==========================================
// Utilidades de estado, direccion, driver y telemetria
// ==========================================
const char* state_to_str(GripperState s) {
  switch (s) {
    case STATE_UNCALIBRATED: return "UNCALIBRATED";
    case STATE_HOMING:       return "HOMING";
    case STATE_OPEN:         return "OPEN";
    case STATE_CLOSING:      return "CLOSING";
    case STATE_CLOSED:       return "CLOSED";
    case STATE_OPENING:      return "OPENING";
    case STATE_FAULT:        return "FAULT";
    default:                 return "FAULT";
  }
}

uint8_t dir_pin_level(bool dir_close) {
  // Por defecto: dir_close=true (horario/cerrar) -> HIGH; dir_close=false (antihorario/abrir) -> LOW
  // Si invert_dir=true se invierte la polaridad logica.
  bool level_high = invert_dir ? (!dir_close) : dir_close;
  return level_high ? HIGH : LOW;
}

void set_direction(bool dir_close) {
  digitalWrite(DIR_PIN, dir_pin_level(dir_close));
  delayMicroseconds(DIR_SETUP_US);
}

void set_driver_enabled(bool enable) {
  driver_enabled = enable;
  // TB6600: LOW energiza bobinas (holding torque); HIGH desenergiza (eje libre)
  digitalWrite(ENABLE_PIN, enable ? LOW : HIGH);
}

int compute_pos_pct() {
  if (steps_max_utiles <= 0) return 0;
  float pct = (static_cast<float>(current_steps) / static_cast<float>(steps_max_utiles)) * 100.0f;
  if (pct < 0.0f) pct = 0.0f;
  if (pct > 100.0f) pct = 100.0f;
  return static_cast<int>(roundf(pct));
}

void send_telemetry() {
  Serial.print("STAT:state=");
  Serial.print(state_to_str(current_state));
  Serial.print(",pos_pct=");
  Serial.print(compute_pos_pct());
  Serial.print(",steps=");
  Serial.print(current_steps);
  Serial.print(",curr_ma=");
  Serial.print(static_cast<int>(roundf(filtered_current_ma)));
  Serial.print(",err=");
  Serial.println(static_cast<int>(last_error));
}

void send_config() {
  Serial.print("CFG:max_steps=");
  Serial.print(steps_max_utiles);
  Serial.print(",invert_dir=");
  Serial.print(invert_dir ? 1 : 0);
  Serial.print(",home_delta_ma=");
  Serial.print(static_cast<int>(roundf(home_delta_ma)));
  Serial.print(",home_ma=");
  Serial.print(static_cast<int>(roundf(home_stop_current_ma)));
  Serial.print(",overcurr_ma=");
  Serial.print(static_cast<int>(roundf(OVERCURRENT_LIMIT_MA)));
  Serial.print(",use_sw=");
  Serial.print(USE_LIMIT_SWITCH ? 1 : 0);
  Serial.print(",sw_pin=");
  Serial.print(LIMIT_SWITCH_PIN);
  Serial.print(",sw_active=");
  Serial.println(digitalRead(LIMIT_SWITCH_PIN) == HIGH ? 1 : 0);
}

void set_state(GripperState next_state, bool emit_now = true) {
  current_state = next_state;
  if (emit_now) {
    send_telemetry();
    last_telemetry_ms = millis();
  }
}

void trigger_fault(ErrorCode err, bool disable_driver = false) {
  last_error = err;
  digitalWrite(LED_PIN, LOW);
  if (disable_driver) {
    set_driver_enabled(false);
  }
  set_state(STATE_FAULT, true);
}

// ==========================================
// Lectura y filtrado de corriente (MAX471)
// ==========================================
float update_current_filter() {
  uint32_t mv = analogReadMilliVolts(CURRENT_PIN);
  float instant_mv = static_cast<float>(mv);
  float instant_ma = (instant_mv * CURRENT_SLOPE) + CURRENT_OFFSET;
  if (instant_ma < 0.0f) instant_ma = 0.0f;

  current_samples_mv[sample_idx] = instant_mv;
  current_samples_ma[sample_idx] = instant_ma;
  sample_idx = (sample_idx + 1) % FILTER_SAMPLES;
  if (sample_count < FILTER_SAMPLES) {
    sample_count++;
  }

  float sum_ma = 0.0f;
  float sum_mv = 0.0f;
  for (int i = 0; i < sample_count; i++) {
    sum_ma += current_samples_ma[i];
    sum_mv += current_samples_mv[i];
  }
  filtered_current_ma = sum_ma / static_cast<float>(sample_count);
  filtered_voltage_mv = sum_mv / static_cast<float>(sample_count);
  last_current_sample_ms = millis();
  return filtered_current_ma;
}

void warm_up_current_filter() {
  for (int i = 0; i < FILTER_SAMPLES; i++) {
    update_current_filter();
    delay(CURRENT_SAMPLE_MS);
  }
}

// ==========================================
// Servicio serial rapido durante movimiento
// ==========================================
void service_during_motion() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\n') {
      serial_rx_buffer.trim();
      if (serial_rx_buffer == "CMD:STOP") {
        stop_requested = true;
        Serial.println("ACK:CMD:STOP");
      } else if (serial_rx_buffer == "CMD:PING") {
        last_ping_ms = millis();
        Serial.println("ACK:CMD:PING");
      }
      serial_rx_buffer = "";
    } else if (c != '\r') {
      if (serial_rx_buffer.length() < MAX_RX_LINE_LEN) {
        serial_rx_buffer += c;
      } else {
        serial_rx_buffer = "";
      }
    }
  }

  unsigned long now = millis();
  if ((now - last_telemetry_ms) >= TELEMETRY_PERIOD_MS) {
    last_telemetry_ms = now;
    send_telemetry();
  }
}

// ==========================================
// Control de motor paso a paso (TB6600)
// ==========================================
unsigned int compute_step_period(int step_idx, int total_steps) {
  int dist_start = step_idx;
  int dist_end = (total_steps - 1) - step_idx;
  int edge_dist = min(dist_start, dist_end);

  if (edge_dist < RAMP_STEPS && total_steps > 2) {
    float ratio = static_cast<float>(edge_dist) / static_cast<float>(RAMP_STEPS);
    float period_val = START_STEP_PERIOD_US - ratio * (START_STEP_PERIOD_US - MIN_STEP_PERIOD_US);
    return static_cast<unsigned int>(max(period_val, static_cast<float>(MIN_STEP_PERIOD_US)));
  }
  return MIN_STEP_PERIOD_US;
}

void emit_step_pulse(unsigned int total_period_us) {
  digitalWrite(STEP_PIN, HIGH);
  delayMicroseconds(PULSE_HIGH_US);
  digitalWrite(STEP_PIN, LOW);

  if (total_period_us > PULSE_HIGH_US) {
    delayMicroseconds(total_period_us - PULSE_HIGH_US);
  } else {
    delayMicroseconds(10);
  }
}

bool move_relative_steps(long delta, bool clamp_to_limits, unsigned int fixed_period_us = 0) {
  if (delta == 0) {
    return true;
  }

  bool dir_close = (delta > 0);
  long total_steps = labs(delta);
  stop_requested = false;

  set_driver_enabled(true);
  set_direction(dir_close);
  digitalWrite(LED_PIN, HIGH);

  unsigned long last_service_ms = millis();

  for (long i = 0; i < total_steps; i++) {
    unsigned long now = millis();
    if ((now - last_service_ms) >= 10) {
      last_service_ms = now;
      service_during_motion();
      if (stop_requested) {
        digitalWrite(LED_PIN, LOW);
        return false;
      }
    }

    unsigned int period_us = (fixed_period_us > 0)
                                 ? fixed_period_us
                                 : compute_step_period(static_cast<int>(i), static_cast<int>(total_steps));
    emit_step_pulse(period_us);

    if (dir_close) {
      current_steps++;
      if (clamp_to_limits && current_steps > steps_max_utiles) {
        current_steps = steps_max_utiles;
      }
    } else {
      current_steps--;
      if (clamp_to_limits && current_steps < 0) {
        current_steps = 0;
      }
    }

    if ((millis() - last_current_sample_ms) >= CURRENT_SAMPLE_MS) {
      float curr = update_current_filter();
      if (curr > OVERCURRENT_LIMIT_MA) {
        trigger_fault(ERR_OVERCURRENT, true);
        return false;
      }
    }
  }

  digitalWrite(LED_PIN, LOW);
  return true;
}

bool move_to_steps(long target_steps) {
  if (target_steps < 0) target_steps = 0;
  if (target_steps > steps_max_utiles) target_steps = steps_max_utiles;
  return move_relative_steps(target_steps - current_steps, true, 0);
}

// ==========================================
// Busqueda segura de tope en un sentido (abrir o cerrar)
// Usa microswitch (si USE_LIMIT_SWITCH y sentido abrir) o MAX471 (adaptativo o fijo)
// ==========================================
EndstopResult seek_endstop(bool dir_close, bool allow_limit_switch) {
  EndstopResult res = {false, 0, 0.0f, 0.0f};

  set_driver_enabled(true);
  set_direction(dir_close);
  digitalWrite(LED_PIN, HIGH);

  unsigned long start_ms = millis();
  unsigned long over_thresh_since_ms = 0;
  unsigned long limit_active_since_ms = 0;
  unsigned long last_service_ms = start_ms;

  float base_sum = 0.0f;
  int base_count = 0;
  bool base_ready = false;

  while (res.steps_moved < HOME_MAX_STEPS) {
    unsigned long now = millis();
    unsigned long elapsed = now - start_ms;

    if (elapsed > HOME_TIMEOUT_MS) {
      digitalWrite(LED_PIN, LOW);
      trigger_fault(ERR_HOME_TIMEOUT, false);
      return res;
    }

    if ((now - last_service_ms) >= 10) {
      last_service_ms = now;
      service_during_motion();
      if (stop_requested) {
        digitalWrite(LED_PIN, LOW);
        set_state(STATE_UNCALIBRATED, true);
        return res;
      }
    }

    emit_step_pulse(HOME_STEP_PERIOD_US);
    res.steps_moved++;
    now = millis();
    elapsed = now - start_ms;

    if ((now - last_current_sample_ms) >= CURRENT_SAMPLE_MS) {
      float curr = update_current_filter();
      if (curr > res.peak_ma) res.peak_ma = curr;

      if (curr > OVERCURRENT_LIMIT_MA) {
        trigger_fault(ERR_OVERCURRENT, true);
        return res;
      }

      // Medir corriente base en movimiento libre entre 140 y 320 ms
      if (elapsed >= HOME_STARTUP_IGNORE_MS && elapsed <= BASELINE_END_MS) {
        base_sum += curr;
        base_count++;
        res.base_ma = base_sum / static_cast<float>(base_count);
      } else if (elapsed > BASELINE_END_MS && !base_ready && base_count > 0) {
        res.base_ma = base_sum / static_cast<float>(base_count);
        base_ready = true;
      }

      // Deteccion por corriente MAX471 (cuando no se usa microswitch en ese extremo)
      if (!allow_limit_switch) {
        bool ready = (home_stop_current_ma > 0.0f) ? (elapsed > HOME_STARTUP_IGNORE_MS) : base_ready;
        if (ready) {
          float threshold = (home_stop_current_ma > 0.0f)
                                ? home_stop_current_ma
                                : (res.base_ma + home_delta_ma);
          if (curr > threshold) {
            if (over_thresh_since_ms == 0) {
              over_thresh_since_ms = now;
            } else if ((now - over_thresh_since_ms) >= HOME_CONFIRM_MS) {
              res.hit = true;
              break;
            }
          } else {
            over_thresh_since_ms = 0;
          }
        }
      }
    }

    // Caso B: deteccion por microswitch NC en extremo abierto
    if (allow_limit_switch) {
      if (digitalRead(LIMIT_SWITCH_PIN) == HIGH) {
        if (limit_active_since_ms == 0) {
          limit_active_since_ms = now;
        } else if ((now - limit_active_since_ms) >= LIMIT_DEBOUNCE_MS) {
          res.hit = true;
          break;
        }
      } else {
        limit_active_since_ms = 0;
      }
    }
  }

  if (!res.hit && current_state != STATE_FAULT && !stop_requested) {
    digitalWrite(LED_PIN, LOW);
    trigger_fault(ERR_HOME_TIMEOUT, false);
    return res;
  }

  // Liberar tension mecanica en sentido opuesto
  set_direction(!dir_close);
  for (int i = 0; i < HOME_RELEASE_STEPS; i++) {
    emit_step_pulse(HOME_STEP_PERIOD_US);
  }
  digitalWrite(LED_PIN, LOW);
  return res;
}

// ==========================================
// Homing rapido (CMD:HOME): busca tope abierto (0%) y estaciona en Home (50%)
// ==========================================
bool perform_homing() {
  last_error = ERR_NONE;
  stop_requested = false;
  is_calibrated = false;
  set_state(STATE_HOMING, true);

  EndstopResult open_res = seek_endstop(false, USE_LIMIT_SWITCH);
  if (!open_res.hit) {
    return false;
  }

  current_steps = 0;
  is_calibrated = true;
  delay(120);

  long home_target = lroundf((static_cast<float>(DEFAULT_HOME_PARK_PCT) / 100.0f) * static_cast<float>(steps_max_utiles));
  if (home_target > 0) {
    if (!move_to_steps(home_target)) {
      if (current_state != STATE_FAULT) {
        is_calibrated = false;
        set_state(STATE_UNCALIBRATED, true);
      }
      return false;
    }
  }

  set_state(STATE_OPEN, true); // Listo en posicion Home (pos_pct=50)
  return true;
}

// ==========================================
// Calibracion completa de 2 extremos (CMD:CALIBRATE[:park_pct])
// 1) Busca tope ABIERTO (antihorario) -> fija 0%
// 2) Busca tope CERRADO (horario) contando pasos -> guarda steps_max_utiles (100%)
// 3) Se posiciona en park_pct (por defecto 0% OPEN, o p. ej. 50% si CMD:CALIBRATE:50)
// ==========================================
bool perform_full_calibration(int park_pct) {
  if (park_pct < 0) park_pct = 0;
  if (park_pct > 100) park_pct = 100;

  last_error = ERR_NONE;
  stop_requested = false;
  is_calibrated = false;
  set_state(STATE_HOMING, true);

  // Fase 1: tope abierto (antihorario)
  EndstopResult open_res = seek_endstop(false, USE_LIMIT_SWITCH);
  if (!open_res.hit) {
    Serial.print("CAL:open_ok=0,open_steps=");
    Serial.print(open_res.steps_moved);
    Serial.print(",open_base_ma=");
    Serial.print(open_res.base_ma, 1);
    Serial.print(",open_peak_ma=");
    Serial.println(open_res.peak_ma, 1);
    return false;
  }
  current_steps = 0;
  delay(150);

  // Fase 2: tope cerrado (horario) para medir carrera total real
  EndstopResult close_res = seek_endstop(true, false);
  if (!close_res.hit) {
    Serial.print("CAL:open_ok=1,close_ok=0,close_steps=");
    Serial.print(close_res.steps_moved);
    Serial.print(",close_base_ma=");
    Serial.print(close_res.base_ma, 1);
    Serial.print(",close_peak_ma=");
    Serial.println(close_res.peak_ma, 1);
    return false;
  }

  int measured_stroke = close_res.steps_moved - HOME_RELEASE_STEPS;
  if (measured_stroke < MIN_VALID_STROKE_STEPS) {
    trigger_fault(ERR_HOME_TIMEOUT, false);
    Serial.print("CAL:open_ok=1,close_ok=0,measured_stroke=");
    Serial.println(measured_stroke);
    return false;
  }

  steps_max_utiles = measured_stroke;
  current_steps = steps_max_utiles;
  is_calibrated = true;

  Serial.print("CAL:open_ok=1,close_ok=1,max_steps=");
  Serial.print(steps_max_utiles);
  Serial.print(",open_base_ma=");
  Serial.print(open_res.base_ma, 1);
  Serial.print(",open_peak_ma=");
  Serial.print(open_res.peak_ma, 1);
  Serial.print(",close_base_ma=");
  Serial.print(close_res.base_ma, 1);
  Serial.print(",close_peak_ma=");
  Serial.println(close_res.peak_ma, 1);

  delay(150);

  // Fase 3: ir a posicion Home (50% por defecto, o park_pct solicitado)
  long target = lroundf((static_cast<float>(park_pct) / 100.0f) * static_cast<float>(steps_max_utiles));
  set_state(target < current_steps ? STATE_OPENING : STATE_CLOSING, true);
  if (move_to_steps(target)) {
    set_state(park_pct <= DEFAULT_HOME_PARK_PCT ? STATE_OPEN : STATE_CLOSED, true);
    return true;
  }
  if (current_state != STATE_FAULT) {
    is_calibrated = false;
    set_state(STATE_UNCALIBRATED, true);
  }
  return false;
}

// ==========================================
// Prueba de firma de corriente en banco (bidireccional)
// delta_steps < 0 -> sentido ABRIR (antihorario)
// delta_steps > 0 -> sentido CERRAR (horario)
// ==========================================
void perform_current_signature_test(int delta_steps, unsigned int period_us) {
  if (delta_steps == 0) delta_steps = -500;
  bool dir_close = (delta_steps > 0);
  int max_steps = abs(delta_steps);
  if (max_steps < 10) max_steps = 10;
  if (max_steps > HOME_MAX_STEPS) max_steps = HOME_MAX_STEPS;
  if (period_us < 700) period_us = 700;
  if (period_us > 5000) period_us = 5000;

  stop_requested = false;
  is_calibrated = false;
  current_state = STATE_UNCALIBRATED;
  set_driver_enabled(true);
  set_direction(dir_close);
  digitalWrite(LED_PIN, HIGH);

  unsigned long start_ms = millis();
  unsigned long last_log_ms = start_ms;

  Serial.print("CURR_TEST:START,dir=");
  Serial.print(dir_close ? "CLOSE_CW" : "OPEN_CCW");
  Serial.print(",period_us=");
  Serial.println(period_us);

  for (int i = 0; i < max_steps; i++) {
    unsigned long now = millis();
    if ((now - start_ms) > HOME_TIMEOUT_MS) {
      Serial.println("CURR_TEST:STOP_REASON=TIMEOUT");
      break;
    }

    emit_step_pulse(period_us);
    now = millis();

    if ((now - last_current_sample_ms) >= CURRENT_SAMPLE_MS) {
      float curr = update_current_filter();
      if (curr > OVERCURRENT_LIMIT_MA) {
        Serial.println("CURR_TEST:STOP_REASON=OVERCURRENT");
        trigger_fault(ERR_OVERCURRENT, true);
        Serial.println("CURR_TEST:END");
        return;
      }
    }

    if ((now - last_log_ms) >= 10) {
      last_log_ms = now;
      service_during_motion();
      if (stop_requested) {
        Serial.println("CURR_TEST:STOP_REASON=USER_STOP");
        break;
      }
      Serial.print("CURR:t_ms=");
      Serial.print(now - start_ms);
      Serial.print(",step=");
      Serial.print(i + 1);
      Serial.print(",mv=");
      Serial.print(filtered_voltage_mv, 1);
      Serial.print(",ma=");
      Serial.println(filtered_current_ma, 1);
    }
  }

  digitalWrite(LED_PIN, LOW);
  Serial.println("CURR_TEST:END");
  send_telemetry();
}

// ==========================================
// Procesamiento de comandos Serial (PC -> ESP32)
// ==========================================
void handle_command(const String &raw_cmd) {
  String cmd = raw_cmd;
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "CMD:ID") {
    Serial.println("ACK:CMD:ID");
    Serial.println("ID:SOFT_GRIPPER_ESP32,fw=1.2");
    return;
  }

  if (cmd == "CMD:PING") {
    last_ping_ms = millis();
    Serial.println("ACK:CMD:PING");
    return;
  }

  if (cmd == "CMD:STOP") {
    stop_requested = false;
    Serial.println("ACK:CMD:STOP");
    send_telemetry();
    return;
  }

  if (cmd == "CMD:HOME") {
    Serial.println("ACK:CMD:HOME");
    perform_homing();
    return;
  }

  if (cmd == "CMD:CALIBRATE" || cmd.startsWith("CMD:CALIBRATE:")) {
    Serial.print("ACK:");
    Serial.println(cmd);
    int park_pct = DEFAULT_HOME_PARK_PCT;
    if (cmd.startsWith("CMD:CALIBRATE:")) {
      park_pct = cmd.substring(14).toInt();
    }
    perform_full_calibration(park_pct);
    return;
  }

  if (cmd == "CMD:OPEN") {
    Serial.println("ACK:CMD:OPEN");
    if (!is_calibrated) {
      last_error = ERR_NOT_CALIBRATED;
      send_telemetry();
      return;
    }
    last_error = ERR_NONE;
    set_state(STATE_OPENING, true);
    if (move_to_steps(0)) {
      set_state(STATE_OPEN, true);
    } else if (current_state != STATE_FAULT) {
      is_calibrated = false;
      set_state(STATE_UNCALIBRATED, true);
    }
    return;
  }

  if (cmd == "CMD:CLOSE") {
    Serial.println("ACK:CMD:CLOSE");
    if (!is_calibrated) {
      last_error = ERR_NOT_CALIBRATED;
      send_telemetry();
      return;
    }
    last_error = ERR_NONE;
    set_state(STATE_CLOSING, true);
    if (move_to_steps(steps_max_utiles)) {
      set_state(STATE_CLOSED, true);
    } else if (current_state != STATE_FAULT) {
      is_calibrated = false;
      set_state(STATE_UNCALIBRATED, true);
    }
    return;
  }

  if (cmd.startsWith("CMD:POS:")) {
    Serial.print("ACK:");
    Serial.println(cmd);
    if (!is_calibrated) {
      last_error = ERR_NOT_CALIBRATED;
      send_telemetry();
      return;
    }
    int pct = cmd.substring(8).toInt();
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;

    long target = lroundf((static_cast<float>(pct) / 100.0f) * static_cast<float>(steps_max_utiles));
    last_error = ERR_NONE;
    set_state(target >= current_steps ? STATE_CLOSING : STATE_OPENING, true);

    if (move_to_steps(target)) {
      set_state(target == 0 ? STATE_OPEN : STATE_CLOSED, true);
    } else if (current_state != STATE_FAULT) {
      is_calibrated = false;
      set_state(STATE_UNCALIBRATED, true);
    }
    return;
  }

  // --- Comandos auxiliares de banco (Fase 0) ---
  if (cmd == "CMD:ZERO") {
    Serial.println("ACK:CMD:ZERO");
    last_error = ERR_NONE;
    current_steps = 0;
    is_calibrated = true;
    set_driver_enabled(true);
    set_state(STATE_OPEN, true);
    return;
  }

  if (cmd.startsWith("CMD:ENABLE:")) {
    Serial.print("ACK:");
    Serial.println(cmd);
    int en = cmd.substring(11).toInt();
    set_driver_enabled(en != 0);
    send_telemetry();
    return;
  }

  if (cmd.startsWith("CMD:INVERT_DIR:")) {
    Serial.print("ACK:");
    Serial.println(cmd);
    invert_dir = (cmd.substring(15).toInt() != 0);
    is_calibrated = false;
    send_config();
    set_state(STATE_UNCALIBRATED, true);
    return;
  }

  if (cmd.startsWith("CMD:JOG:")) {
    Serial.print("ACK:");
    Serial.println(cmd);
    long delta = cmd.substring(8).toInt();
    if (delta > JOG_MAX_DELTA) delta = JOG_MAX_DELTA;
    if (delta < -JOG_MAX_DELTA) delta = -JOG_MAX_DELTA;

    last_error = ERR_NONE;
    GripperState prev_state = current_state;
    set_state(delta >= 0 ? STATE_CLOSING : STATE_OPENING, true);

    if (move_relative_steps(delta, false, 1500)) {
      if (!is_calibrated) {
        set_state(STATE_UNCALIBRATED, true);
      } else if (current_steps <= 0) {
        current_steps = 0;
        set_state(STATE_OPEN, true);
      } else {
        set_state(STATE_CLOSED, true);
      }
    } else if (current_state != STATE_FAULT) {
      set_state(prev_state, true);
    }
    return;
  }

  if (cmd == "CMD:CONFIG") {
    Serial.println("ACK:CMD:CONFIG");
    send_config();
    return;
  }

  if (cmd.startsWith("CMD:SET_MAX:")) {
    Serial.print("ACK:");
    Serial.println(cmd);
    int val = cmd.substring(12).toInt();
    if (val >= 50 && val <= 4000) {
      steps_max_utiles = val;
    }
    send_config();
    send_telemetry();
    return;
  }

  if (cmd.startsWith("CMD:SET_DELTA_MA:")) {
    Serial.print("ACK:");
    Serial.println(cmd);
    int val = cmd.substring(17).toInt();
    if (val >= 20 && val <= 1500) {
      home_delta_ma = static_cast<float>(val);
      home_stop_current_ma = 0.0f; // Activar modo adaptativo
    }
    send_config();
    return;
  }

  if (cmd.startsWith("CMD:SET_HOME_MA:")) {
    Serial.print("ACK:");
    Serial.println(cmd);
    int val = cmd.substring(16).toInt();
    if (val == 0 || (val >= 200 && val < static_cast<int>(OVERCURRENT_LIMIT_MA))) {
      home_stop_current_ma = static_cast<float>(val);
    }
    send_config();
    return;
  }

  if (cmd.startsWith("CMD:CURR_TEST:")) {
    Serial.print("ACK:");
    Serial.println(cmd);
    String arg = cmd.substring(14);
    int sep = arg.indexOf(':');
    int delta_steps = -500;
    unsigned int period_us = TEST_STEP_PERIOD_US;
    if (sep >= 0) {
      delta_steps = arg.substring(0, sep).toInt();
      period_us = static_cast<unsigned int>(arg.substring(sep + 1).toInt());
    } else {
      delta_steps = arg.toInt();
    }
    perform_current_signature_test(delta_steps, period_us);
    return;
  }

  last_error = ERR_INVALID_CMD;
  Serial.print("ACK:ERR:");
  Serial.println(cmd);
  send_telemetry();
}

void poll_serial() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\n') {
      handle_command(serial_rx_buffer);
      serial_rx_buffer = "";
    } else if (c != '\r') {
      if (serial_rx_buffer.length() < MAX_RX_LINE_LEN) {
        serial_rx_buffer += c;
      } else {
        serial_rx_buffer = "";
      }
    }
  }
}

// ==========================================
// Setup y Loop principal
// ==========================================
void setup() {
  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  pinMode(ENABLE_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  pinMode(CURRENT_PIN, INPUT);
  pinMode(LIMIT_SWITCH_PIN, INPUT_PULLUP);

  set_driver_enabled(true); // Mantener TB6600 habilitado (LOW) para holding torque
  digitalWrite(STEP_PIN, LOW);
  digitalWrite(DIR_PIN, dir_pin_level(false));
  digitalWrite(LED_PIN, LOW);

  analogSetPinAttenuation(CURRENT_PIN, ADC_11db);

  Serial.begin(SERIAL_BAUD);
  unsigned long t0 = millis();
  while (!Serial && (millis() - t0 < 2000)) {
    delay(10);
  }

  warm_up_current_filter();
  last_ping_ms = millis();
  last_telemetry_ms = millis();

  current_state = STATE_UNCALIBRATED;
  send_telemetry();
}

void loop() {
  poll_serial();

  unsigned long now = millis();
  if ((now - last_current_sample_ms) >= CURRENT_SAMPLE_MS) {
    update_current_filter();
  }

  if ((now - last_telemetry_ms) >= TELEMETRY_PERIOD_MS) {
    last_telemetry_ms = now;
    send_telemetry();
  }
}
