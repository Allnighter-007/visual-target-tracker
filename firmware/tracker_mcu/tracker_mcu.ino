// Pan-tilt motor controller for Arduino Uno/Nano and ESP32.
// Receives angles over USB serial, moves two servos smoothly, and stays safe when the host does not.
// Logic lives in tracker_core.h; this file only connects it to the hardware.
#include <Arduino.h>
#include <EEPROM.h>

#include "tracker_core.h"

#ifndef USE_PCA9685
#define USE_PCA9685 0           // 1: servos on a PCA9685 I2C board instead of direct pins
#endif

// ---- wiring --------------------------------------------------------------------------------------
#if defined(ESP32)
const uint8_t PAN_PIN = 18, TILT_PIN = 19, LED_TARGET = 2, LED_STOP = 4, BUTTON = 27;
#else
const uint8_t PAN_PIN = 9, TILT_PIN = 10, LED_TARGET = 7, LED_STOP = 8, BUTTON = 2;
#endif
const int SERVO_MIN_US = 500, SERVO_MAX_US = 2500;          // check against your servo's datasheet
const uint32_t BAUD = 115200;
const uint16_t LOOP_US = 10000;                             // 100 Hz motion smoothing
const uint32_t EEPROM_MAGIC = 0x54524B31;                   // "TRK1": change if Settings changes
const uint8_t DEBOUNCE_LOOPS = 2;

// ---- servo output --------------------------------------------------------------------------------
#if USE_PCA9685
#include <Wire.h>
const uint8_t PCA_ADDR = 0x40;

void pcaWrite(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(PCA_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

void servoBegin() {
  Wire.begin();
  pcaWrite(0x00, 0x10);         // sleep: the prescaler can only be changed while asleep
  pcaWrite(0xFE, 121);          // 25 MHz / (4096 * 50 Hz) - 1
  pcaWrite(0x00, 0x20);         // wake, auto-increment registers
  delay(1);
  pcaWrite(0x00, 0xA0);         // restart outputs
}

void servoWrite(uint8_t i, int us) {
  const uint16_t ticks = (uint32_t)us * 4096UL / 20000UL;
  Wire.beginTransmission(PCA_ADDR);
  Wire.write(0x06 + 4 * i);
  Wire.write(0);
  Wire.write(0);
  Wire.write(ticks & 0xFF);
  Wire.write(ticks >> 8);
  Wire.endTransmission();
}
#else
#if defined(ESP32)
#include <ESP32Servo.h>
#else
#include <Servo.h>
#endif
Servo servos[2];

void servoWrite(uint8_t i, int us) { servos[i].writeMicroseconds(us); }

void servoBegin();              // defined below: it needs the home position first
#endif

// ---- glue ----------------------------------------------------------------------------------------
void writeSerial(const uint8_t *data, size_t n) { Serial.write(data, n); }

TrackerCore core(writeSerial);

int toMicros(float centideg) {
  return SERVO_MIN_US + (int)(centideg * (SERVO_MAX_US - SERVO_MIN_US) / 18000.0f + 0.5f);
}

#if !USE_PCA9685
void servoBegin() {
  servoWrite(0, toMicros(core.pos[0]));     // set the pulse before attaching, or the head jumps to 90 degrees
  servoWrite(1, toMicros(core.pos[1]));
  servos[0].attach(PAN_PIN, SERVO_MIN_US, SERVO_MAX_US);
  servos[1].attach(TILT_PIN, SERVO_MIN_US, SERVO_MAX_US);
}
#endif

void loadSettings() {
  uint32_t magic;
  EEPROM.get(0, magic);
  if (magic == EEPROM_MAGIC) EEPROM.get(sizeof magic, core.cfg);
  core.begin();
}

void saveSettings() {           // only on an explicit SAVE: EEPROM wears out after ~100k writes
  EEPROM.put(0, EEPROM_MAGIC);
  EEPROM.put(sizeof EEPROM_MAGIC, core.cfg);
#if defined(ESP32)
  EEPROM.commit();
#endif
}

void checkButton() {            // wired between the pin and GND
  static uint8_t pressed = 0;
  pressed = digitalRead(BUTTON) == LOW ? (pressed < 255 ? pressed + 1 : 255) : 0;
  core.buttonHeld = pressed >= DEBOUNCE_LOOPS;
  if (core.buttonHeld && !core.estopped) core.estop();
}

void setup() {
  pinMode(LED_TARGET, OUTPUT);
  pinMode(LED_STOP, OUTPUT);
  pinMode(BUTTON, INPUT_PULLUP);
#if defined(ESP32)
  EEPROM.begin(sizeof EEPROM_MAGIC + sizeof(Settings));
#endif
  Serial.begin(BAUD);
  loadSettings();
  servoBegin();
  core.sendBoot();
}

void loop() {
  static uint32_t last = micros();
  while (Serial.available() > 0) core.onByte(Serial.read(), millis());
  const uint32_t now = micros();
  if (now - last < LOOP_US) return;
  const float dt = (now - last) * 1e-6f;
  last = now;
  checkButton();
  core.step(millis(), dt > 0.05f ? 0.05f : dt);
  for (uint8_t i = 0; i < 2; i++) servoWrite(i, toMicros(core.pos[i]));
  digitalWrite(LED_TARGET, core.onTarget && !core.watchdog && !core.estopped);
  digitalWrite(LED_STOP, core.estopped || (core.watchdog && (millis() / 250) % 2));    // solid = stop, blink = no link
  if (core.saveRequested) {
    core.saveRequested = false;
    saveSettings();
  }
}
