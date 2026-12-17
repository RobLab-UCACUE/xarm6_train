#include <Arduino.h>
#include <math.h>

// ==========================================
// Pines y configuración de hardware
// ==========================================
constexpr int STEP_PIN = 25;     // Hacia conversor 3.3V->5V -> PUL+ (TB6600)
constexpr int DIR_PIN = 26;      // Hacia conversor 3.3V->5V -> DIR+ (TB6600)
constexpr int ENABLE_PIN = 27;   // Hacia conversor 3.3V->5V -> ENA+ (TB6600)
constexpr int LED_PIN = 2;
constexpr int CURRENT_PIN = 32;  // Pin ADC1 (GPIO 32..35)

// Parámetros mecánicos y de corriente (ajustar tras calibración en banco)
constexpr int STEPS_MAX_UTILES = 1200;     // Carrera útil máxima en pasos (según micropaso DIP)
constexpr int HOME_MAX_STEPS = 2500;       // Máximo de pasos permitidos en homing
constexpr int HOME_RELEASE_STEPS = 15;     // Pasos de liberación tras detectar tope
constexpr unsigned long HOME_TIMEOUT_MS = 4000;

constexpr unsigned int PULSE_HIGH_US = 12; // >= 10 us requerido por optoacopladores TB6600
constexpr unsigned int MIN_STEP_DELAY_US = 450;
constexpr unsigned int START_STEP_DELAY_US = 1400;
constexpr int RAMP_STEPS = 80;

// Calibración MAX471 / sensor de corriente (en mA)
constexpr float CURRENT_SLOPE = 0.9452f;
constexpr float CURRENT_OFFSET = 1.0544f;
constexpr float HOME_STOP_CURRENT_MA = 950.0f;   // Umbral de tope si aplica Caso A
constexpr float OVERCURRENT_LIMIT_MA = 2500.0f;  // Corte de seguridad por atasco/sobrecorriente

// Tiempos de protocolo y telemetría (ms)
constexpr unsigned long SERIAL_BAUD = 115200;
constexpr unsigned long TELEMETRY_PERIOD_MS = 50; // 20 Hz
constexpr unsigned long PING_TIMEOUT_MS = 2000;   // Referencia de enlace con host

// ==========================================
// Estados del Gripper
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

GripperState current_state = STATE_UNCALIBRATED;
ErrorCode last_error = ERR_NONE;

long current_steps = 0;
bool is_calibrated = false;
bool stop_requested = false;

// Filtro de media móvil para corriente
constexpr int FILTER_SAMPLES = 16;
float current_samples[FILTER_SAMPLES] = {0.0f};
int sample_idx = 0;
int sample_count = 0;
float filtered_current_ma = 0.0f;

unsigned long last_telemetry_ms = 0;
unsigned long last_ping_ms = 0;
String serial_rx_buffer = "";

// ==========================================
// Utilidades de estado y telemetría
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

int compute_pos_pct() {
  if (STEPS_MAX_UTILES <= 0) return 0;
  float pct = (static_cast<float>(current_steps) / static_cast<float>(STEPS_MAX_UTILES)) * 100.0f;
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

void set_state(GripperState next_state, bool emit_now = true) {
  current_state = next_state;
  if (emit_now) {
    send_telemetry();
    last_telemetry_ms = millis();
  }
}

void trigger_fault(ErrorCode err) {
  last_error = err;
  // Mantener bobinas energizadas salvo que se requiera liberar en falla severa
  digitalWrite(LED_PIN, LOW);
  set_state(STATE_FAULT, true);
}

// ==========================================
// Lectura y filtrado de corriente (MAX471)
// ==========================================
float update_current_filter() {
  uint32_t mv = analogReadMilliVolts(CURRENT_PIN);
  float instant_ma = (static_cast<float>(mv) * CURRENT_SLOPE) + CURRENT_OFFSET;
  if (instant_ma < 0.0f) instant_ma = 0.0f;

  current_samples[sample_idx] = instant_ma;
  sample_idx = (sample_idx + 1) % FILTER_SAMPLES;
  if (sample_count < FILTER_SAMPLES) {
    sample_count++;
  }

  float sum = 0.0f;
  for (int i = 0; i < sample_count; i++) {
    sum += current_samples[i];
  }
  filtered_current_ma = sum / static_cast<float>(sample_count);
  return filtered_current_ma;
}

void warm_up_current_filter() {
  for (int i = 0; i < FILTER_SAMPLES; i++) {
    update_current_filter();
    delay(2);
  }
}

// ==========================================
// Control de motor paso a paso (TB6600)
// ==========================================
unsigned int compute_step_delay(int step_idx, int total_steps) {
  int dist_start = step_idx;
  int dist_end = (total_steps - 1) - step_idx;
  int edge_dist = min(dist_start, dist_end);

  if (edge_dist < RAMP_STEPS && total_steps > 2) {
    float ratio = static_cast<float>(edge_dist) / static_cast<float>(RAMP_STEPS);
    float delay_val = START_STEP_DELAY_US - ratio * (START_STEP_DELAY_US - MIN_STEP_DELAY_US);
    return static_cast<unsigned int>(max(delay_val, static_cast<float>(MIN_STEP_DELAY_US)));
  }
  return MIN_STEP_DELAY_US;
}

void single_pulse(bool dir_close, unsigned int half_period_us) {
  // Ajustar sentido: dir_close = true -> cerrar (aumenta pasos), false -> abrir (disminuye pasos)
  digitalWrite(DIR_PIN, dir_close ? HIGH : LOW);
  digitalWrite(STEP_PIN, HIGH);
  delayMicroseconds(PULSE_HIGH_US);
  digitalWrite(STEP_PIN, LOW);

  if (half_period_us > PULSE_HIGH_US) {
    delayMicroseconds(half_period_us - PULSE_HIGH_US);
  } else {
    delayMicroseconds(5);
  }

  if (dir_close) {
    current_steps++;
  } else {
    current_steps--;
  }
}

bool move_to_steps(long target_steps, bool check_stop_current) {
  if (target_steps < 0) target_steps = 0;
  if (target_steps > STEPS_MAX_UTILES) target_steps = STEPS_MAX_UTILES;

  long delta = target_steps - current_steps;
  if (delta == 0) {
    return true;
  }

  bool dir_close = (delta > 0);
  int total_steps = static_cast<int>(labs(delta));
  stop_requested = false;

  digitalWrite(ENABLE_PIN, LOW); // Energizar driver TB6600
  digitalWrite(LED_PIN, HIGH);

  unsigned long last_rx_check = millis();

  for (int i = 0; i < total_steps; i++) {
    // Permitir lectura rápida de comandos (ej. CMD:STOP) cada ~10 ms
    if (millis() - last_rx_check >= 10) {
      last_rx_check = millis();
      while (Serial.available() > 0) {
        char c = static_cast<char>(Serial.read());
        if (c == '\n') {
          serial_rx_buffer.trim();
          if (serial_rx_buffer == "CMD:STOP") {
            stop_requested = true;
          } else if (serial_rx_buffer == "CMD:PING") {
            last_ping_ms = millis();
            Serial.println("ACK:CMD:PING");
          }
          serial_rx_buffer = "";
        } else if (c != '\r') {
          serial_rx_buffer += c;
        }
      }
    }

    if (stop_requested) {
      digitalWrite(LED_PIN, LOW);
      return false;
    }

    unsigned int step_delay = compute_step_delay(i, total_steps);
    single_pulse(dir_close, step_delay);

    if (i % 10 == 0) {
      float curr = update_current_filter();
      if (curr > OVERCURRENT_LIMIT_MA) {
        digitalWrite(LED_PIN, LOW);
        trigger_fault(ERR_OVERCURRENT);
        return false;
      }
      if (check_stop_current && i > 80 && curr > HOME_STOP_CURRENT_MA) {
        digitalWrite(LED_PIN, LOW);
        return true; // Tope detectado por corriente
      }
    }
  }

  digitalWrite(LED_PIN, LOW);
  return true;
}

bool perform_homing() {
  last_error = ERR_NONE;
  stop_requested = false;
  set_state(STATE_HOMING, true);

  digitalWrite(ENABLE_PIN, LOW);
  digitalWrite(LED_PIN, HIGH);

  unsigned long start_ms = millis();
  int steps_moved = 0;
  bool contact_detected = false;

  // Avanzar lentamente hacia el extremo abierto (paso = 0) con timeout y corte de sobrecorriente
  while (steps_moved < HOME_MAX_STEPS) {
    if ((millis() - start_ms) > HOME_TIMEOUT_MS) {
      digitalWrite(LED_PIN, LOW);
      trigger_fault(ERR_HOME_TIMEOUT);
      return false;
    }

    if (stop_requested) {
      digitalWrite(LED_PIN, LOW);
      return false;
    }

    // Velocidad moderada y constante para homing seguro
    digitalWrite(DIR_PIN, LOW);
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(PULSE_HIGH_US);
    digitalWrite(STEP_PIN, LOW);
    delayMicroseconds(900);
    steps_moved++;

    if (steps_moved % 10 == 0) {
      float curr = update_current_filter();
      if (curr > OVERCURRENT_LIMIT_MA) {
        digitalWrite(LED_PIN, LOW);
        trigger_fault(ERR_OVERCURRENT);
        return false;
      }
      if (steps_moved > 100 && curr > HOME_STOP_CURRENT_MA) {
        contact_detected = true;
        break;
      }
    }
  }

  if (!contact_detected) {
    digitalWrite(LED_PIN, LOW);
    trigger_fault(ERR_HOME_TIMEOUT);
    return false;
  }

  // Liberar tensión mecánica leve en sentido opuesto
  for (int i = 0; i < HOME_RELEASE_STEPS; i++) {
    digitalWrite(DIR_PIN, HIGH);
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(PULSE_HIGH_US);
    digitalWrite(STEP_PIN, LOW);
    delayMicroseconds(900);
  }

  current_steps = 0;
  is_calibrated = true;
  digitalWrite(LED_PIN, LOW);
  set_state(STATE_OPEN, true);
  return true;
}

// ==========================================
// Procesamiento de comandos Serial (PC -> ESP32)
// ==========================================
void handle_command(const String &raw_cmd) {
  String cmd = raw_cmd;
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "CMD:PING") {
    last_ping_ms = millis();
    Serial.println("ACK:CMD:PING");
    return;
  }

  if (cmd == "CMD:STOP") {
    stop_requested = true;
    Serial.println("ACK:CMD:STOP");
    send_telemetry();
    return;
  }

  if (cmd == "CMD:HOME") {
    Serial.println("ACK:CMD:HOME");
    perform_homing();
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
    if (move_to_steps(0, false)) {
      set_state(STATE_OPEN, true);
    } else if (current_state != STATE_FAULT) {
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
    if (move_to_steps(STEPS_MAX_UTILES, false)) {
      set_state(STATE_CLOSED, true);
    } else if (current_state != STATE_FAULT) {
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

    long target = lroundf((static_cast<float>(pct) / 100.0f) * static_cast<float>(STEPS_MAX_UTILES));
    last_error = ERR_NONE;
    set_state(target >= current_steps ? STATE_CLOSING : STATE_OPENING, true);

    if (move_to_steps(target, false)) {
      if (target == 0) {
        set_state(STATE_OPEN, true);
      } else if (target >= STEPS_MAX_UTILES) {
        set_state(STATE_CLOSED, true);
      } else {
        // Estado intermedio o estabilizado reportado en telemetría
        send_telemetry();
      }
    } else if (current_state != STATE_FAULT) {
      set_state(STATE_UNCALIBRATED, true);
    }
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
      serial_rx_buffer += c;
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

  // Mantener TB6600 habilitado (LOW) y LED apagado al inicio
  digitalWrite(ENABLE_PIN, LOW);
  digitalWrite(STEP_PIN, LOW);
  digitalWrite(DIR_PIN, LOW);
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
  update_current_filter();

  unsigned long now = millis();
  if ((now - last_telemetry_ms) >= TELEMETRY_PERIOD_MS) {
    last_telemetry_ms = now;
    send_telemetry();
  }
}