// Mokap hardware trigger firmware
//
// Two timing modes picked automatically from the board and the pin:
//
// - HARDWARE (Uno, Nano, Pro Mini, Mega 2560, Leonardo, Micro, on the pins listed below):
//   the 16-bit Timer1 drives the pin.
//      Frequency is exact for most frame rates (100 Hz: prescaler 8, 20000 counts), otherwise within ~40 ppm.
//      Range: 0.24 Hz to 8 MHz at 16 MHz.
//      Uno / Nano / Pro Mini (ATmega328P, ATmega168), Leonardo / Micro (ATmega32U4): pin 9 or 10
//      Mega 2560: pin 11 or 12
//
// - SOFTWARE (any other board or pin): edges timed with micros() in the main loop. Frequency correct on
//   average (edges are scheduled, not delayed, so no drift), but each edge can be late by a few microseconds.
//
// In both cases accuracy is the board's oscillator (crystal: ~50 ppm, ceramic resonator: up to ~0.5 %).
//
// Serial protocol (115200 baud, newline-terminated commands):
//   PING                      -> PONG
//   ID?                       -> PWM_TRIGGER_V2.0 HARDWARE (if this board has Timer1 pins), else PWM_TRIGGER_V2.0 SOFTWARE
//   START <pin> <freq> [duty] -> OK, or "OK WARNING: ..." (software timing on this pin, rounded frequency, ...)
//   STOP <pin>                -> OK
// Duty cycle in % (default 50).

const long SERIAL_BAUD_RATE = 115200;
const char FIRMWARE_ID[] = "PWM_TRIGGER_V2.0";

#if defined(__AVR_ATmega328P__) || defined(__AVR_ATmega168__) || defined(__AVR_ATmega32U4__)
#define HAS_TIMER1 1
const int PIN_OC1A = 9;
const int PIN_OC1B = 10;
#elif defined(__AVR_ATmega2560__)
#define HAS_TIMER1 1
const int PIN_OC1A = 11;
const int PIN_OC1B = 12;
#else
#define HAS_TIMER1 0
#endif

// Current output
enum Mode { IDLE, HARDWARE, SOFTWARE };
Mode mode = IDLE;
int activePin = -1;

// LED blinks like the trigger output (lags by a few microseconds, trigger is unaffected)
int ledSourcePin = -1;

// Serial command buffer
char lineBuffer[48];
uint8_t lineLength = 0;

// Software mode: periods in 1/256 us, so non-integer periods are right on average
uint32_t swPeriodQ = 0;
uint32_t swHighQ = 0;
uint32_t swRiseUs = 0;       // time of last rising edge
uint32_t swRiseFrac = 0;     // fractional part (1/256 us)
bool swHigh = false;

void setup() {
  Serial.begin(SERIAL_BAUD_RATE);

#ifdef LED_BUILTIN
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);
#endif
}

void loop() {
  if (mode == SOFTWARE) {
    softwareTick();
  }

  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineLength > 0) {
        lineBuffer[lineLength] = '\0';
        lineLength = 0;
        processCommand(String(lineBuffer));
      }
    } else if (lineLength < sizeof(lineBuffer) - 1) {
      lineBuffer[lineLength++] = c;
    }

    if (mode == SOFTWARE) {
      softwareTick();
    }
  }

  if (mode == HARDWARE) {
    mirrorLed();
  }
}

// LED

void setLed(bool on) {
#ifdef LED_BUILTIN
  if (ledSourcePin >= 0) {
    digitalWrite(LED_BUILTIN, on ? HIGH : LOW);
  }
#endif
}

void mirrorLed() {
#ifdef LED_BUILTIN
  if (ledSourcePin < 0) {
    return;
  }
  // read the port register directly: digitalRead() turns off the timer output on PWM pins
  bool state = *portInputRegister(digitalPinToPort(ledSourcePin)) & digitalPinToBitMask(ledSourcePin);
  digitalWrite(LED_BUILTIN, state);
#endif
}

// Hardware mode

#if HAS_TIMER1
const uint16_t PRESCALERS[] = {1, 8, 64, 256, 1024};
const uint8_t PRESCALER_BITS[] = {
  _BV(CS10),
  _BV(CS11),
  _BV(CS11) | _BV(CS10),
  _BV(CS12),
  _BV(CS12) | _BV(CS10),
};

void stopTimer1() {
  TCCR1B = 0;   // Clock off
  TCCR1A = 0;   // Outputs disconnected from the pins
  TCNT1 = 0;
}

// Returns the freq produced (or 0 if oor)
float startTimer1(int pin, float frequency, float duty) {
  // Smallest prescaler whose period fits in 16 bits
  int p = -1;
  uint32_t counts = 0;
  for (int i = 0; i < 5; i++) {
    float c = (float)F_CPU / ((float)PRESCALERS[i] * frequency);
    if (c >= 2.0 && c <= 65536.0) {
      p = i;
      counts = (uint32_t)(c + 0.5);
      if (counts > 65536UL) counts = 65536UL;
      break;
    }
  }
  if (p < 0) {
    return 0.0;
  }

  // Output high for (OCR1x + 1) counts out of (TOP + 1)
  uint32_t high = (uint32_t)(counts * duty / 100.0 + 0.5);
  if (high < 1) high = 1;
  if (high > counts - 1) high = counts - 1;

  stopTimer1();
  digitalWrite(pin, LOW);
  pinMode(pin, OUTPUT);

  ICR1 = (uint16_t)(counts - 1);
  if (pin == PIN_OC1A) {
    OCR1A = (uint16_t)(high - 1);
    TCCR1A = _BV(COM1A1) | _BV(WGM11);   // non-inverting on OC1A
  } else {
    OCR1B = (uint16_t)(high - 1);
    TCCR1A = _BV(COM1B1) | _BV(WGM11);   // Non-inverting on OC1B
  }
  TCCR1B = _BV(WGM13) | _BV(WGM12) | PRESCALER_BITS[p];

  return (float)F_CPU / ((float)PRESCALERS[p] * (float)counts);
}

bool isTimer1Pin(int pin) {
  return pin == PIN_OC1A || pin == PIN_OC1B;
}
#else
bool isTimer1Pin(int) {
  return false;
}
#endif

// Software mode

// Returns frequency produced (or 0 if oor)
float startSoftware(int pin, float frequency, float duty) {
  float periodUs = 1e6 / frequency;
  if (periodUs < 50.0 || periodUs > 16.0e6) {   // Period must fit in 32 bits at 1/256 us so 20 kHz - 0.0625 Hz
    return 0.0;
  }

  swPeriodQ = (uint32_t)(periodUs * 256.0 + 0.5);
  swHighQ = (uint32_t)(swPeriodQ * (duty / 100.0) + 0.5);
  if (swHighQ < 256) swHighQ = 256;                      // High at least 1 us
  if (swHighQ > swPeriodQ - 256) swHighQ = swPeriodQ - 256;

  pinMode(pin, OUTPUT);
  digitalWrite(pin, HIGH);
  swRiseUs = micros();
  swRiseFrac = 0;
  swHigh = true;

  return 256.0e6 / (float)swPeriodQ;
}

void softwareTick() {
  uint32_t now = micros();

  if (swHigh) {
    uint32_t fallUs = swRiseUs + ((swRiseFrac + swHighQ) >> 8);
    if ((int32_t)(now - fallUs) >= 0) {
      digitalWrite(activePin, LOW);
      setLed(false);
      swHigh = false;
    }
  } else {
    uint32_t total = swRiseFrac + swPeriodQ;
    uint32_t nextRiseUs = swRiseUs + (total >> 8);
    if ((int32_t)(now - nextRiseUs) >= 0) {
      digitalWrite(activePin, HIGH);
      setLed(true);
      swHigh = true;
      // Next edges scheduled from current's *planned* time (so delays dont accumulate)
      swRiseUs = nextRiseUs;
      swRiseFrac = total & 0xFF;

      // Skip the missed pulses
      if ((int32_t)(now - swRiseUs) > (int32_t)(swPeriodQ >> 8)) {
        swRiseUs = now;
        swRiseFrac = 0;
      }
    }
  }
}

// Start / stop

void stopOutput() {
#if HAS_TIMER1
  if (mode == HARDWARE) {
    stopTimer1();
  }
#endif
  if (activePin >= 0) {
    pinMode(activePin, OUTPUT);
    digitalWrite(activePin, LOW);
  }
#ifdef LED_BUILTIN
  if (ledSourcePin >= 0) {
    digitalWrite(LED_BUILTIN, LOW);
  }
#endif
  mode = IDLE;
  activePin = -1;
  ledSourcePin = -1;
}

void handleStart(String cmd) {
  // START <pin> <freq> [duty]
  int s1 = cmd.indexOf(' ');
  int s2 = cmd.indexOf(' ', s1 + 1);
  if (s1 == -1 || s2 == -1) {
    Serial.println("ERROR: Malformed START command.");
    return;
  }
  int s3 = cmd.indexOf(' ', s2 + 1);

  int pin = cmd.substring(s1 + 1, s2).toInt();
  float frequency = (s3 == -1 ? cmd.substring(s2 + 1) : cmd.substring(s2 + 1, s3)).toFloat();
  float duty = (s3 == -1) ? 50.0 : cmd.substring(s3 + 1).toFloat();

  if (pin < 0 || pin >= NUM_DIGITAL_PINS) {
    Serial.println("ERROR: Invalid pin.");
    return;
  }
  if (!(frequency > 0.0) || !(duty > 0.0 && duty < 100.0)) {
    Serial.println("ERROR: Invalid frequency or duty cycle (0 < duty < 100).");
    return;
  }

  stopOutput();

  bool hardware = isTimer1Pin(pin);
  float actual = 0.0;
#if HAS_TIMER1
  if (hardware) {
    actual = startTimer1(pin, frequency, duty);
  }
#endif
  if (!hardware) {
    actual = startSoftware(pin, frequency, duty);
  }

  if (actual <= 0.0) {
    Serial.println(hardware ? "ERROR: Frequency out of range (0.24 Hz to 8 MHz at 16 MHz)."
                            : "ERROR: Frequency out of range (0.0625 Hz to 20 kHz in software mode).");
    return;
  }

  mode = hardware ? HARDWARE : SOFTWARE;
  activePin = pin;

#ifdef LED_BUILTIN
  ledSourcePin = (pin == LED_BUILTIN) ? -1 : pin;
  if (mode == SOFTWARE) {
    setLed(swHigh);
  }
#endif

  if (!hardware) {
    Serial.print("OK WARNING: software timing on pin ");
    Serial.print(pin);
#if HAS_TIMER1
    Serial.print(" (microsecond jitter). Use pin ");
    Serial.print(PIN_OC1A);
    Serial.print(" or ");
    Serial.print(PIN_OC1B);
    Serial.println(" for hardware timing");
#else
    Serial.println(" (microsecond jitter): this board has no supported hardware timer");
#endif
  }
  else if (fabs(actual - frequency) > frequency * 1e-4) {
    Serial.print("OK WARNING: closest frequency is ");
    Serial.print(actual, 4);
    Serial.println(" Hz");
  }
#ifdef LED_BUILTIN
  else if (pin == LED_BUILTIN) {
    Serial.println("OK WARNING: trigger pin is the built-in LED pin, LED skipped");
  }
#endif
  else {
    Serial.println("OK");
  }
}

void processCommand(String cmd) {
  cmd.trim();

  if (cmd.equalsIgnoreCase("PING")) {
    Serial.println("PONG");
  }

  else if (cmd.equalsIgnoreCase("ID?")) {
    Serial.print(FIRMWARE_ID);
    Serial.println(HAS_TIMER1 ? " HARDWARE" : " SOFTWARE");
  }

  else if (cmd.startsWith("START")) {
    handleStart(cmd);
  }

  else if (cmd.startsWith("STOP")) {
    if (cmd.indexOf(' ') == -1) {
      Serial.println("ERROR: Malformed STOP command.");
      return;
    }
    int pin = cmd.substring(cmd.indexOf(' ') + 1).toInt();
    stopOutput();
    if (pin >= 0 && pin < NUM_DIGITAL_PINS) {
      pinMode(pin, OUTPUT);
      digitalWrite(pin, LOW);
    }
    Serial.println("OK");
  }

  else {
    Serial.println("ERROR: Unknown command.");
  }
}
