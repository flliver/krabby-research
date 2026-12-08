# Wiring

The Schemdraw sheet records the leader Mega's wiring:

- `leader_i2c_chain` — the I²C chain (Qwiic adapter → LSM6DSO IMU → SSD1306 OLED at
  `0x3D` → INA228 monitors), battery power distribution and common ground, and Orin
  power control (the D38-switched Orin supply relay, the status LED, and the USB
  serial link; see [Power safety](../../docs/POWER_SAFETY.md)).

Render and validate the documentation with:

```sh
make -C assets/wiring render
```

Open the SVG under `generated/sheets/` for a scalable diagram, or the PNG for a preview.
Each diagram module's filename is its canonical name and the basename of every
generated format.
