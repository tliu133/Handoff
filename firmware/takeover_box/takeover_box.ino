// Takeover box: one LED that asks for help and one push button that takes / hands back control.
//
// Wiring (Arduino Nano):
//   D3 -> 220 ohm -> LED anode, LED cathode -> GND
//   D2 -> push button -> GND (internal pull-up, pressed reads LOW)
//
// Serial protocol, 115200 baud, newline terminated:
//   host -> box   L1 / L0   LED on / off
//                 ?         report state
//   box  -> host  B         button pressed (sent once per press, after debouncing)
//                 S,<led>,<button>
//
// If the host goes quiet for more than WATCHDOG_MS while the LED is on, the LED blinks so that
// a crashed control loop is visible from across the room.

const uint8_t LED_PIN = 3;
const uint8_t BUTTON_PIN = 2;
const unsigned long BAUD = 115200;
const unsigned long DEBOUNCE_MS = 25;
const unsigned long WATCHDOG_MS = 2000;
const unsigned long BLINK_MS = 150;

bool ledOn = false;
bool buttonState = false;      // debounced
bool lastReading = false;
unsigned long lastChangeMs = 0;
unsigned long lastHostMs = 0;

char lineBuf[8];
uint8_t lineLen = 0;

void handleLine() {
  if (lineLen == 2 && lineBuf[0] == 'L') {
    ledOn = (lineBuf[1] == '1');
  } else if (lineLen == 1 && lineBuf[0] == '?') {
    Serial.print("S,");
    Serial.print(ledOn ? 1 : 0);
    Serial.print(',');
    Serial.println(buttonState ? 1 : 0);
  }
  lastHostMs = millis();
}

void readSerial() {
  while (Serial.available() > 0) {
    const char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) {
        handleLine();
      }
      lineLen = 0;
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    } else {
      lineLen = 0;  // garbage, start over
    }
  }
}

void readButton() {
  const bool reading = (digitalRead(BUTTON_PIN) == LOW);
  const unsigned long now = millis();
  if (reading != lastReading) {
    lastReading = reading;
    lastChangeMs = now;
  }
  if (reading != buttonState && now - lastChangeMs >= DEBOUNCE_MS) {
    buttonState = reading;
    if (buttonState) {
      Serial.println('B');
    }
  }
}

void driveLed() {
  bool level = ledOn;
  if (ledOn && millis() - lastHostMs > WATCHDOG_MS) {
    level = ((millis() / BLINK_MS) % 2) == 0;
  }
  digitalWrite(LED_PIN, level ? HIGH : LOW);
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  digitalWrite(LED_PIN, LOW);
  Serial.begin(BAUD);
}

void loop() {
  readSerial();
  readButton();
  driveLed();
}
