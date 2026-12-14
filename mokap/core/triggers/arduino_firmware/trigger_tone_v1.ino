// Trigger firmware with high-precision timing via tone()
// Supports frequencies >= 31 Hz and 50% duty cycle only

const long SERIAL_BAUD_RATE = 115200;
const String FIRMWARE_ID = "PWM_TRIGGER_TONE_V1.1";

int ledSourcePin = -1;
const String LED_PIN_WARNING = "OK WARNING: trigger pin is the built-in LED pin, LED skipped";

void setup() {
  Serial.begin(SERIAL_BAUD_RATE);

#ifdef LED_BUILTIN
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);
#endif
}

void loop() {
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    if (command.length() > 0) {
      processCommand(command);
    }
  }
  mirrorLed();
}

// LED lags by a few microseconds, but the trigger signal is unaffected
void mirrorLed() {
#ifdef LED_BUILTIN
  if (ledSourcePin < 0) {
    return;
  }
#ifdef __AVR__
  // read the port register directly: digitalRead() can disable timer outputs on PWM pins
  bool state = *portInputRegister(digitalPinToPort(ledSourcePin)) & digitalPinToBitMask(ledSourcePin);
#else
  bool state = digitalRead(ledSourcePin);
#endif
  digitalWrite(LED_BUILTIN, state);
#endif
}

void processCommand(String cmd) {
   if (cmd.equalsIgnoreCase("PING")) {
    Serial.println("PONG");
    return;
  }

  else if (cmd.equalsIgnoreCase("ID?")) {
    Serial.println(FIRMWARE_ID);
  }

  else if (cmd.startsWith("START")) {
    int firstSpace = cmd.indexOf(' ');
    int secondSpace = cmd.indexOf(' ', firstSpace + 1);

    if (firstSpace != -1 && secondSpace != -1) {
      String pinStr = cmd.substring(firstSpace + 1, secondSpace);
      String freqStr = cmd.substring(secondSpace + 1);

      int pin = pinStr.toInt();
      // On AVR boards (Uno, Nano), tone() requires an *unsigned int* for frequency
      unsigned int frequency = freqStr.toInt();

      // the minimum frequency for tone() on Uno/Nano is 31 Hz
      if (pin > 0 && frequency >= 31) {
        tone(pin, frequency);
#ifdef LED_BUILTIN
        if (pin == LED_BUILTIN) {
          ledSourcePin = -1;
          Serial.println(LED_PIN_WARNING);
        } else {
          ledSourcePin = pin;
          digitalWrite(LED_BUILTIN, HIGH);
          Serial.println("OK");
        }
#else
        Serial.println("OK");
#endif
      } else {
        Serial.println("ERROR: Invalid pin or frequency (must be >= 31 Hz).");
      }
    } else {
      Serial.println("ERROR: Malformed START command.");
    }
  }

  else if (cmd.startsWith("STOP")) {
    int spaceIndex = cmd.indexOf(' ');
    if (spaceIndex != -1) {
      String pinStr = cmd.substring(spaceIndex + 1);
      int pin = pinStr.toInt();

      noTone(pin);
      pinMode(pin, OUTPUT);
      digitalWrite(pin, LOW);
#ifdef LED_BUILTIN
      if (pin == ledSourcePin) {
        digitalWrite(LED_BUILTIN, LOW);
        ledSourcePin = -1;
      }
#endif
      Serial.println("OK");
    } else {
      Serial.println("ERROR: Malformed STOP command.");
    }
  }

  else {
    Serial.println("ERROR: Unknown command.");
  }
}