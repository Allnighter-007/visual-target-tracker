# Hardware

## Wiring (direct servo pins)

```
 5-6 V supply (>= 5 A)            Arduino Nano/Uno            Laptop / Pi
  +  ---+------------- servo V+ (both)                        
        |  [470-1000 uF capacitor, + to V+, - to GND]
  -  ---+------------- servo GND (both) ---- GND
                       pan signal  --------- D9
                       tilt signal --------- D10        USB ------ USB
                       on-target LED + 330 ohm D7
                       stop LED + 330 ohm --- D8
                       e-stop button to GND - D2
```

ESP32 pins are in [firmware/README.md](../firmware/README.md).

With a PCA9685: SDA and SCL to the board, **VCC to the board's logic voltage** (3.3 V for ESP32 and Pi, 5 V for Uno),
**V+ to the servo supply**. VCC and V+ are different rails: never join them. Pan is channel 0, tilt channel 1.

## Power rules

- Never power the servos from the Arduino's 5 V pin or a Pi. An MG996R can draw about 2.5 A when stalled; the voltage
  dips, the board resets and the head twitches.
- Join all grounds: supply, microcontroller, servos. Without a common ground the signal has no reference.
- Put the capacitor close to the servos, with the correct polarity.
- The e-stop button is read by software. For a real emergency stop, also put a **switch in the servo supply's + wire**.
- Check that the servo accepts the supply voltage (MG996R: 4.8-7.2 V, SG90: about 5 V).

## Mechanics

- Fit the horns with the servo at 90 degrees (powered, firmware running) so the head looks straight ahead at home.
- Balance the camera over the tilt axis. A front-heavy camera makes the tilt servo hunt.
- Leave a loop of slack in the camera cable and fix it to the base.
- Set `min_deg` and `max_deg` about 5 degrees before the mechanical stops.
- On a Pi, do not drive servos with RPi.GPIO software PWM: it jitters. Use the MCU or a PCA9685.
- Pi 5 and Jetson need a fan.

## Bill of materials

| Part | Basic | Recommended | Advanced |
|---|---|---|---|
| Servos | 2x SG90 (light camera only, slow) | 2x MG996R or DS3218 | serial bus servos or BLDC gimbal |
| Bracket | plastic SG90 kit | metal pan-tilt bracket | machined or 3D-printed |
| Controller | Arduino Nano | ESP32 or Nano + PCA9685 | driver made for the servos |
| Camera | webcam you own | Logitech C270/C920 or Pi Camera Module 3 | global-shutter camera |
| Computer | laptop | laptop, then Raspberry Pi 5 | Pi 5 + Hailo AI HAT+ or Jetson Orin Nano |
| Supply | 5 V 2 A | 5-6 V, 5 A or more | per servo datasheet |
| Other | capacitor, button, 2 LEDs, 2x 330 ohm | same, plus supply switch | same |

Bus servos and BLDC gimbals need a new `Actuator` class. Prices vary too much by country to list here.
