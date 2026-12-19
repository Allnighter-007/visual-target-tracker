// Runs the real firmware core on a PC. stdin lines: "<time_ms> <hex bytes or ->"; "<time_ms> B<0|1>" = button.
// After each line the core steps at 10 ms intervals up to that time. Frames go to stdout as hex.
#include "../firmware/tracker_mcu/tracker_core.h"

static void out(const uint8_t *d, size_t n) {
  for (size_t i = 0; i < n; i++) printf("%02X", d[i]);
  printf("\n");
}

int main() {
  TrackerCore core(out);
  core.sendBoot();
  uint32_t now = 0;
  static char line[4096], hex[4096];
  unsigned long t;
  while (fgets(line, sizeof line, stdin) && sscanf(line, "%lu %4095s", &t, hex) == 2) {
    while (now + 10 <= t) {
      now += 10;
      if (core.buttonHeld) core.estop();
      core.step(now, 0.01f);
    }
    if (hex[0] == 'B' && (hex[1] == '0' || hex[1] == '1') && hex[2] == 0) { core.buttonHeld = hex[1] == '1'; continue; }
    for (char *p = hex; p[0] && p[1] && hex[0] != '-'; p += 2) {
      unsigned v;
      sscanf(p, "%2x", &v);
      core.onByte((uint8_t)v, now);
    }
  }
}
