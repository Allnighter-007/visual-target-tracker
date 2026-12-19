# Firmware

| File | Purpose |
|---|---|
| `tracker_mcu/tracker_mcu.ino` | pins, servos, LEDs, button, EEPROM |
| `tracker_mcu/tracker_core.h` | protocol, limits, smoothing, watchdog, e-stop (no Arduino code, tested on the PC) |

## Flash

PlatformIO (`pip install platformio`), from this folder:

```bash
pio run -e uno -t upload        # or: nano, esp32, uno_pca9685, esp32_pca9685_cobs
```

Arduino IDE: open `tracker_mcu/tracker_mcu.ino`, install *Servo* (Uno/Nano) or *ESP32Servo*, choose the board, upload.
To use a PCA9685, change `USE_PCA9685` to 1 at the top. Close the Serial Monitor before starting the tracker.

**Apple Silicon:** PlatformIO's AVR compiler is an Intel program. `Bad CPU type in executable` means Rosetta is
missing: `softwareupdate --install-rosetta`. The ESP32 builds do not need it.

## Pins

| | Uno / Nano | ESP32 |
|---|---|---|
| Pan, tilt signal | 9, 10 | 18, 19 |
| On-target LED | 7 | 2 |
| Stop LED (solid = e-stop, blinking = no host) | 8 | 4 |
| E-stop button to GND | 2 | 27 |
| PCA9685 SDA, SCL | A4, A5 | 21, 22 |

## Protocol

115200 baud. `<BODY*XX>\n`, where XX is the XOR of the body bytes in hex. Angles are in centidegrees.

| Message | Meaning |
|---|---|
| `S,seq,pan,tilt,flags` | move; flag 1 = on target |
| `H,seq` / `E,seq` / `R,seq` | home / e-stop / reset (refused while the button is held) |
| `C,seq,key,value` | `PMIN PMAX TMIN TMAX PHOME THOME SLEW` (centidegrees), `WDH` (s), `SAVE` (write EEPROM) |
| `A,seq,pan,tilt,status` | telemetry at 20 Hz; status bits: 1 moving, 2 e-stop, 4 watchdog, 8 on target |
| `B,ready` / `X,code` | booted / error: 1 checksum, 2 framing, 3 command |

`A` reports where the servos are *told* to be. Hobby servos have no feedback wire, so a stalled servo is invisible.

`USE_COBS=1` sends the same bodies with COBS framing and CRC-16 instead. Set `serial.framing: cobs` on the host too.

Limits and home are stored in RAM and re-sent by the host. Only `SAVE` writes EEPROM, so the board boots with them.
The host does not send `SAVE` by itself. If your head cannot safely reach 90/90, change the defaults in `Settings`.
