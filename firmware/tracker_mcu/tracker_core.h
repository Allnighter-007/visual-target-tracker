// Protocol, motion and safety logic. No Arduino dependencies, so tests/test_firmware.py can compile
// and run exactly this code on a PC. Keep in step with tracker/actuators/motion.py.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef USE_COBS
#define USE_COBS 0              // 0: <BODY*XX>\n with XOR checksum, 1: COBS + CRC16
#endif

const uint8_t MAX_BODY = 48;                  // same as protocol.py
const uint8_t RX_SIZE = MAX_BODY + 8;
const uint16_t WATCHDOG_MS = 500;
const uint16_t TELEMETRY_MS = 50;
const float SMOOTH_TAU_S = 0.025f;

enum Status : uint8_t { ST_MOVING = 1, ST_ESTOP = 2, ST_WATCHDOG = 4, ST_ON_TARGET = 8 };
enum Error : uint8_t { ERR_NONE = 0, ERR_CHECKSUM = 1, ERR_FRAME = 2, ERR_COMMAND = 3 };

inline uint16_t crc16(const uint8_t *data, uint8_t n) {     // CRC-16/CCITT-FALSE
  uint16_t crc = 0xFFFF;
  while (n--) {
    crc ^= (uint16_t)(*data++) << 8;
    for (uint8_t i = 0; i < 8; i++) crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
  }
  return crc;
}

struct Settings {               // all angles in centidegrees; stored in EEPROM
  int32_t lo[2] = {1000, 4000};
  int32_t hi[2] = {17000, 14000};
  int32_t home[2] = {9000, 9000};
  int32_t slew = 20000;         // per second
  int32_t watchdogHomeS = 0;    // 0 = hold forever
};

class TrackerCore {
 public:
  Settings cfg;
  float pos[2];                 // where the servos are told to be right now
  bool estopped = false, watchdog = false, onTarget = false;

  // Writes one complete frame; supplied by the sketch (Serial) or the test harness (stdout).
  typedef void (*WriteFn)(const uint8_t *data, size_t n);
  explicit TrackerCore(WriteFn write) : write_(write) { begin(); }

  void begin() {                // start at home: the only position known to be safe
    for (uint8_t i = 0; i < 2; i++) pos[i] = target_[i] = cfg.home[i];
  }

  void sendBoot() { send("B,ready"); }

  // Called for every received byte. Never blocks and never waits for more data.
  void onByte(uint8_t b, uint32_t now) {
#if USE_COBS
    if (b == 0) {
      if (len_ > 0) finishFrame(now);
      len_ = 0;
      overflow_ = false;
      return;
    }
#else
    if (b == '<') {             // always a fresh start, so one damaged frame cannot spoil the next
      if (active_) sendError(ERR_FRAME);
      active_ = true;
      len_ = 0;
      return;
    }
    if (!active_) return;
    if (b == '>') {
      finishFrame(now);
      active_ = false;
      return;
    }
#endif
    if (overflow_) return;
    if (len_ >= RX_SIZE - 1) {
      sendError(ERR_FRAME);
      len_ = 0;
      active_ = false;
      overflow_ = USE_COBS;     // COBS: skip everything up to the next zero
      return;
    }
    rx_[len_++] = b;
  }

  // Called at a fixed rate (100-200 Hz). dt in seconds.
  void step(uint32_t now, float dt) {
    if (hadCommand_ && !estopped && !homing_) {
      const uint32_t silent = now - lastCommand_;           // unsigned: correct when millis() wraps
      if (silent > WATCHDOG_MS && !watchdog) {
        watchdog = true;
        hold();                                             // link lost: stop where we are
      }
      if (cfg.watchdogHomeS > 0 && silent > (uint32_t)cfg.watchdogHomeS * 1000UL) goHome();
    }
    const float maxMove = cfg.slew * dt;
    for (uint8_t i = 0; i < 2; i++) {
      const float gap = target_[i] - pos[i];
      float move = gap * (dt < SMOOTH_TAU_S ? dt / SMOOTH_TAU_S : 1.0f);
      if (move > maxMove) move = maxMove;
      if (move < -maxMove) move = -maxMove;
      pos[i] += move;
      if (fabsf(target_[i] - pos[i]) < 2.0f) pos[i] = target_[i];
    }
    if (now - lastTelemetry_ >= TELEMETRY_MS) {
      lastTelemetry_ = now;
      char body[MAX_BODY];
      snprintf(body, sizeof body, "A,%u,%ld,%ld,%u", (unsigned)seq_, lroundf(pos[0]), lroundf(pos[1]),
               (unsigned)status());
      send(body);
    }
  }

  void estop() {                // also called directly by the physical button
    estopped = true;
    homing_ = false;
    hold();
  }

  uint8_t status() const {
    const bool moving = fabsf(target_[0] - pos[0]) > 10 || fabsf(target_[1] - pos[1]) > 10;
    return (moving ? ST_MOVING : 0) | (estopped ? ST_ESTOP : 0) | (watchdog ? ST_WATCHDOG : 0) |
           (onTarget ? ST_ON_TARGET : 0);
  }

  bool buttonHeld = false;      // a reset is refused while the physical button is pressed
  bool saveRequested = false;   // the sketch writes `cfg` to EEPROM and clears this

 private:
  WriteFn write_;
  float target_[2];
  uint8_t rx_[RX_SIZE];
  uint8_t len_ = 0;
  bool active_ = false, overflow_ = false, hadCommand_ = false, homing_ = false;
  uint32_t lastCommand_ = 0, lastTelemetry_ = 0;
  uint16_t seq_ = 0;

  void hold() { target_[0] = pos[0]; target_[1] = pos[1]; }

  void setTarget(int32_t pan, int32_t tilt) {
    homing_ = false;
    if (estopped) return;
    const int32_t wanted[2] = {pan, tilt};
    for (uint8_t i = 0; i < 2; i++) {       // final limit check, whatever the host asked for
      const int32_t v = wanted[i] < cfg.lo[i] ? cfg.lo[i] : wanted[i];
      target_[i] = v > cfg.hi[i] ? cfg.hi[i] : v;
    }
  }

  void goHome() {
    setTarget(cfg.home[0], cfg.home[1]);
    homing_ = true;             // the host may disconnect right after this, so let the move finish
  }

  void alive(uint32_t now) { lastCommand_ = now; hadCommand_ = true; watchdog = false; }

  void finishFrame(uint32_t now) {
#if USE_COBS
    uint8_t out = 0, i = 0;     // decoding in place is safe: the output is never ahead of the input
    while (i < len_) {
      const uint8_t code = rx_[i++];
      if (code - 1 > len_ - i) return sendError(ERR_FRAME);
      for (uint8_t k = 1; k < code; k++) rx_[out++] = rx_[i++];
      if (i < len_) rx_[out++] = 0;
    }
    if (out < 3 || crc16(rx_, out - 2) != (((uint16_t)rx_[out - 2] << 8) | rx_[out - 1]))
      return sendError(ERR_CHECKSUM);
    rx_[out - 2] = 0;
#else
    if (len_ < 4 || rx_[len_ - 3] != '*') return sendError(ERR_FRAME);
    uint8_t sum = 0;
    for (uint8_t i = 0; i < len_ - 3; i++) sum ^= rx_[i];
    const int8_t h = hexValue(rx_[len_ - 2]), l = hexValue(rx_[len_ - 1]);
    if (h < 0 || l < 0 || sum != ((h << 4) | l)) return sendError(ERR_CHECKSUM);
    rx_[len_ - 3] = 0;
#endif
    if (!execute((char *)rx_, now)) sendError(ERR_COMMAND);
  }

  static int8_t hexValue(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  }

  static bool toInt(const char *s, int32_t &out) {          // strict, unlike atol(): "12x" is an error
    char *end;
    if (s == nullptr || *s == 0) return false;
    out = strtol(s, &end, 10);
    return *end == 0;
  }

  bool execute(char *body, uint32_t now) {
    char *part[6];
    uint8_t n = 0;
    for (char *p = strtok(body, ","); p != nullptr; p = strtok(nullptr, ",")) {
      if (n == 6) return false;
      part[n++] = p;
    }
    int32_t seq, a, b, flags;
    if (n < 2 || part[0][1] != 0 || !toInt(part[1], seq)) return false;
    switch (part[0][0]) {
      case 'S':
        if (n != 5 || !toInt(part[2], a) || !toInt(part[3], b) || !toInt(part[4], flags)) return false;
        alive(now);
        onTarget = flags & 1;
        setTarget(a, b);
        break;
      case 'H':
        if (n != 2) return false;
        alive(now);
        goHome();
        break;
      case 'E':
        if (n != 2) return false;
        estop();
        break;
      case 'R':
        if (n != 2 || buttonHeld) return false;
        estopped = false;
        hold();                 // never jump to a target from before the stop
        break;
      case 'C':
        if (n != 4 || !toInt(part[3], a) || !configure(part[2], a)) return false;
        break;
      default:
        return false;
    }
    seq_ = (uint16_t)seq;
    return true;
  }

  bool configure(const char *key, int32_t v) {
    if (!strcmp(key, "SAVE")) return saveRequested = true;
    if (!strcmp(key, "WDH")) { if (v < 0 || v > 3600) return false; cfg.watchdogHomeS = v; return true; }
    if (!strcmp(key, "SLEW")) { if (v <= 0 || v > 100000) return false; cfg.slew = v; return true; }
    if (v < 0 || v > 18000) return false;
    const uint8_t axis = key[0] == 'P' ? 0 : key[0] == 'T' ? 1 : 2;
    if (axis == 2) return false;
    if (!strcmp(key + 1, "MIN")) cfg.lo[axis] = v;
    else if (!strcmp(key + 1, "MAX")) cfg.hi[axis] = v;
    else if (!strcmp(key + 1, "HOME")) cfg.home[axis] = v;
    else return false;
    return true;
  }

  void sendError(uint8_t code) {
    char body[8];
    snprintf(body, sizeof body, "X,%u", (unsigned)code);
    send(body);
  }

  void send(const char *body) {
    const uint8_t n = strlen(body);
    uint8_t out[MAX_BODY + 8];
#if USE_COBS
    uint8_t raw[MAX_BODY + 2];
    memcpy(raw, body, n);
    const uint16_t crc = crc16(raw, n);
    raw[n] = crc >> 8;
    raw[n + 1] = crc & 0xFF;
    uint8_t w = 1, codeAt = 0;
    for (uint8_t i = 0; i < n + 2; i++) {
      if (raw[i] == 0) { out[codeAt] = w - codeAt; codeAt = w++; }
      else out[w++] = raw[i];
    }
    out[codeAt] = w - codeAt;
    out[w++] = 0;
    write_(out, w);
#else
    uint8_t sum = 0;
    for (uint8_t i = 0; i < n; i++) sum ^= (uint8_t)body[i];
    const int w = snprintf((char *)out, sizeof out, "<%s*%02X>\n", body, sum);
    write_(out, w);
#endif
  }
};
