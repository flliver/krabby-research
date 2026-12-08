from dataclasses import dataclass
from pathlib import Path

import schemdraw.elements as elm

from diagram import Diagram
from theme import INK, MUTED, drawing


WIRE_WIDTH = 1.4
BUNDLE_WIDTH = 2.4
OUTLINE_WIDTH = 1.2
PIN_LENGTH = 0.35
SENSE_COLOR = "#167b83"
SWITCHED_COLOR = "#b3261e"
MODULE_HEIGHT = 3.6
POWER_Y = -5.7


@dataclass(frozen=True)
class Board:
    x: float
    y: float
    width: float
    height: float

    @property
    def top(self) -> float:
        return self.y + self.height

    @property
    def right(self) -> float:
        return self.x + self.width


def build(svg_path: Path) -> None:
    with drawing(svg_path) as diagram:
        diagram.config(font="Arial", fontsize=10, lw=WIRE_WIDTH)

        def text(at, label, size=10, align="center", color=INK):
            # Label has a default (0.1, 0.1) local center; cancel it for exact placement.
            diagram.add(elm.Label().at(at).theta(0).label(
                label, fontsize=size, halign=align, color=color,
                loc="center", ofst=(-0.1, -0.1), valign="center"))

        def wire(points, *, bundle=False, color=INK):
            for start, end in zip(points, points[1:]):
                diagram.add(elm.Line().at(start).to(end).color(color)
                            .linewidth(BUNDLE_WIDTH if bundle else WIRE_WIDTH).hold())

        def ground(at):
            diagram.add(elm.Ground().at(at).hold())

        def converter_input(box, plus_offset, minus_offset):
            plus = port(box, "L", plus_offset, "IN +")
            wire([plus, (plus[0] - 0.45, plus[1])])
            text((plus[0] - 0.6, plus[1]), "Octopus +", 9, "right")
            minus = port(box, "L", minus_offset, "IN −")
            wire([minus, (minus[0] - 0.45, minus[1])])
            ground((minus[0] - 0.45, minus[1]))

        def dot(at):
            diagram.add(elm.Dot(radius=0.055).at(at).hold())

        def rectangle(left, bottom, right, top):
            diagram.add(elm.Rect((left, bottom), (right, top),
                                lw=OUTLINE_WIDTH).at((0, 0)).theta(0).hold())

        def board(x, y, width, height, title, detail, *, top_connector=False):
            result = Board(x, y, width, height)
            rectangle(x, y, result.right, result.top)
            inset = 0.5 if top_connector else 0
            text((x + width / 2, result.top - 0.35 - inset), title, 11)
            text((x + width / 2, result.top - 0.8 - inset), detail)
            wire([(x, result.top - 1.15 - inset),
                  (result.right, result.top - 1.15 - inset)])
            return result

        def port(box, side, offset, name="", *, bundle=False):
            # Individual terminals sit on the board boundary; connector groups are outlined.
            # Offsets are measured from the lower/left board edge.
            if side in ("L", "R"):
                x = box.x if side == "L" else box.right
                y = box.y + offset
                direction = -1 if side == "L" else 1
                end = (x + direction * PIN_LENGTH, y)
                label_at = (x - direction * 0.23, y + (0.3 if name == "+" else 0.07))
                align = "left" if side == "L" else "right"
            else:
                x = box.x + offset
                y = box.top if side == "T" else box.y
                direction = 1 if side == "T" else -1
                end = (x, y + direction * PIN_LENGTH)
                label_at = (x, y - 0.5 if side == "T" else y + 0.35)
                align = "center"
            wire([(x, y), end], bundle=bundle)
            if bundle:
                rectangle(x - 0.12, y - 0.16, x + 0.12, y + 0.16)
            else:
                # Opaque fill and higher z-order mask both the outline and wiring.
                diagram.add(elm.Dot(radius=0.075, open=True, zorder=10)
                            .at((x, y)).fill("white").linewidth(WIRE_WIDTH).hold())
            if name:
                text(label_at, name, align=align)
            return end

        def cable(start, end, label=None):
            wire([start, end], bundle=True)
            if label:
                text(((start[0] + end[0]) / 2, start[1] + 0.42), label)

        text((-13.0, 10.4), "Leader — System interconnections", 16, "left")
        text((-13.0, 9.65), "Board interfaces, battery power, and Orin power control · not to scale",
             align="left")

        leader = board(0, -1.7, 4.0, MODULE_HEIGHT + 1.7, "A1 · Leader Mega", "I²C host")
        adapter = board(5.8, 0, 3.6, MODULE_HEIGHT, "A2 · Qwiic adapter", "3.3 V interface")
        for offset, mega_name, adapter_name in [
            (2.05, "3V3", "VCC"), (1.5, "GND", "GND"),
            (0.95, "D20 / SDA", "SDA"), (0.4, "D21 / SCL", "SCL"),
        ]:
            source = port(leader, "R", offset - leader.y, mega_name)
            destination = port(adapter, "L", offset, adapter_name)
            wire([source, destination])

        imu = board(11.5, 0, 3.8, MODULE_HEIGHT, "U1 · LSM6DSO IMU", "I²C 0x6B")
        oled = board(17.4, 0, 4.0, MODULE_HEIGHT, "U2 · SSD1306 OLED", "I²C 0x3D · 128 × 64")
        pack = board(23.5, 0, 4.8, MODULE_HEIGHT, "U3 · Pack INA228", "I²C 0x40")
        midpoint = board(30.4, 0, 4.8, MODULE_HEIGHT, "U4 · Midpoint INA228", "I²C 0x41")
        previous = port(adapter, "R", 1.3, "Qwiic", bundle=True)
        for module in (imu, oled, pack, midpoint):
            incoming = port(module, "L", 1.3, "Qwiic", bundle=True)
            cable(previous, incoming, "Qwiic")
            previous = port(module, "R", 1.3, "Qwiic", bundle=True)

        vin_minus = port(pack, "B", 0.8, "VIN−")
        pack_vbus = port(pack, "B", pack.width / 2, "VBUS")
        vin_plus = port(pack, "B", pack.width - 0.8, "VIN+")
        midpoint_vbus = port(midpoint, "B", midpoint.width / 2, "VBUS")
        text((pack.x + pack.width / 2, 4.1), "U3: SHUNT open · VBUS open")

        # Orin power control, left of A1. The relay contact sits in PS2's +12 V lead;
        # 0 V runs straight to the J401, and the USB ground joins it to Mega GND.
        relay = board(-7.6, 0.55, 4.8, 3.65, "K1 · 5 V relay module", "HiLetgo 30 A · jumper H",
                      top_connector=True)
        for mega_y, mega_name, relay_name in [
            (2.0, "5V", "DC+"), (1.5, "GND", "DC−"), (1.0, "D38", "IN"),
        ]:
            wire([port(leader, "L", mega_y - leader.y, mega_name),
                  port(relay, "R", mega_y - relay.y, relay_name)])

        orin_supply = board(-13.0, 5.0, 4.6, 3.6, "PS2 · Orin converter",
                            "Pack → 12 V / 5 A · part TBD")
        converter_input(orin_supply, 2.0, 1.0)
        orin = board(-2.0, 5.0, 4.6, 3.6, "A3 · Seeed J401 / Orin NX", "auto-power-on enabled")
        supply_negative = port(orin_supply, "R", 2.0, "OUT −")
        supply_positive = port(orin_supply, "R", 1.0, "OUT +")
        orin_negative = port(orin, "L", 2.0, "DC −")
        orin_positive = port(orin, "L", 1.0, "DC +")

        com = port(relay, "T", 0.8, "COM")
        normally_open = port(relay, "T", 2.4, "NO")
        # NC is unused: terminal only, no lead.
        nc_x = relay.x + 4.0
        diagram.add(elm.Dot(radius=0.075, open=True, zorder=10)
                    .at((nc_x, relay.top)).fill("white").linewidth(WIRE_WIDTH).hold())
        text((nc_x, relay.top - 0.5), "NC")
        line_y = supply_positive[1]
        wire([supply_positive, (com[0], line_y), com], color=SWITCHED_COLOR)
        text(((supply_positive[0] + com[0]) / 2, line_y + 0.3), "+12 V", 9, color=SWITCHED_COLOR)
        wire([normally_open, (normally_open[0], line_y), orin_positive], color=SWITCHED_COLOR)
        text(((normally_open[0] + orin_positive[0]) / 2, line_y + 0.3), "switched +12 V", 9,
             color=SWITCHED_COLOR)
        wire([supply_negative, orin_negative])
        text(((supply_negative[0] + orin_negative[0]) / 2, supply_negative[1] + 0.3),
             "0 V · direct, not through K1", 9)

        usb_orin = port(orin, "B", 0.35 - orin.x, "USB host", bundle=True)
        usb_mega = port(leader, "T", 0.35, bundle=True)
        cable(usb_orin, usb_mega)
        text((0.6, 4.35), "USB serial · BATT and PWR messages", 9, "left")

        # Status LED: D40 → R1 → D1 → ground, with each label beside its part.
        led_pin = port(leader, "L", 0.0 - leader.y, "D40")
        resistor = diagram.add(elm.Resistor().at((led_pin[0] - 0.25, 0.0)).left()
                               .length(1.8).hold())
        wire([led_pin, resistor.start])
        led = diagram.add(elm.LED().at(resistor.end).left().length(2.0).hold())
        ground(led.end)
        resistor_x = (resistor.start.x + resistor.end.x) / 2
        text((resistor_x, 0.42), "R1", 9)
        text((resistor_x, -0.42), "value unrecorded", 9, color=MUTED)
        text((led.end.x - 0.45, 0.0), "D1 · red status LED", 9, "right")

        mega_supply = board(-13.0, -2.4, 4.6, 3.4, "PS1 · Mega converter",
                            "Pack → 7.5 V · part TBD")
        converter_input(mega_supply, 1.5, 1.0)
        for mega_y, mega_name, supply_name in [(-0.9, "Barrel +", "OUT +"),
                                               (-1.4, "Barrel −", "OUT −")]:
            wire([port(leader, "L", mega_y - leader.y, mega_name),
                  port(mega_supply, "R", mega_y - mega_supply.y, supply_name)])
        text((-7.6, -0.6), "+7.5 V", 9)
        text((-7.6, -1.7), "0 V", 9)

        shield = board(0, -6.8, 4.0, 3.6, "Krabby-Uno v0.2", "Shield", top_connector=True)
        mega_headers = port(leader, "B", leader.width / 2, bundle=True)
        shield_headers = port(shield, "T", shield.width / 2, "Mega headers", bundle=True)
        cable(mega_headers, shield_headers)
        text((mega_headers[0] - 0.4, -2.45), "Stacking headers", align="right")
        mega_ground = port(leader, "B", 3.4, "GND")
        ground(mega_ground)

        motor_power = []
        for header, role, bottom, height, positive, negative, shield_offset in [
            ("J1", "FL", -4.1, 3.2, 0.5, 1.5, 1.3), ("J2", "FR", -9.8, 2.7, 1.1, 0.5, 0.5),
        ]:
            motor = board(7.3, bottom, 4.7, height, f"{role} MCU board", "Drives 3 motors")
            control = port(motor, "L", 0.8, "2×10", bundle=True)
            motor_power.append(port(motor, "R", positive, "Power +"))
            # Returns land on the Octopus − bus, drawn as ground.
            motor_return = port(motor, "R", negative, "Power −")
            wire([motor_return, (motor_return[0] + 0.5, motor_return[1])])
            ground((motor_return[0] + 0.5, motor_return[1]))
            source = port(shield, "R", shield_offset, header, bundle=True)
            elbow_x = (shield.right + motor.x) / 2
            wire([source, (elbow_x, source[1]), (elbow_x, control[1]), control], bundle=True)
            text(((elbow_x + control[0]) / 2, control[1] + 0.65), "20-pin\nribbon")

        # Battery polarity and order are unchanged: positive on the left.
        def battery(positive_x, name):
            positive = (positive_x, POWER_Y)
            symbol = diagram.add(elm.Battery().at(positive).right().length(4.0).hold())
            negative = tuple(symbol.end)
            text((positive_x + 2.0, POWER_Y + 1.05), f"Battery {name} · 12 V", 11)
            text((positive_x + 1.25, POWER_Y + 0.4), "+")
            text((positive_x + 2.75, POWER_Y + 0.4), "−")
            return positive, negative

        battery_b_pos, battery_b_neg = battery(pack_vbus[0], "B")
        battery_a_pos, battery_a_neg = battery(midpoint_vbus[0], "A")
        wire([battery_b_neg, battery_a_pos])
        wire([pack_vbus, battery_b_pos])
        wire([midpoint_vbus, battery_a_pos])
        dot(battery_b_pos)
        dot(battery_a_pos)

        fuse = diagram.add(elm.Fuse().at(battery_b_pos).left().length(2.6)
                           .label("F1 · 150 A", fontsize=10).hold())
        shunt = diagram.add(elm.Resistor().at(fuse.end).left().length(2.6)
                            .label("Shunt", fontsize=10).hold())
        wire([vin_minus, (vin_minus[0], -1.5), (shunt.end.x, -1.5), shunt.end], color=SENSE_COLOR)
        # This is the only crossing: VIN+ bridges VBUS without connecting.
        crossing_x = pack_vbus[0]
        bridge_y = -2.5
        wire([vin_plus, (vin_plus[0], bridge_y), (crossing_x + 0.22, bridge_y)], color=SENSE_COLOR)
        diagram.add(elm.Arc2(k=0.8).at((crossing_x + 0.22, bridge_y))
                    .to((crossing_x - 0.22, bridge_y)).color(SENSE_COLOR)
                    .linewidth(WIRE_WIDTH).hold())
        wire([(crossing_x - 0.22, bridge_y), (shunt.start.x, bridge_y), shunt.start], color=SENSE_COLOR)
        dot(shunt.start)
        dot(shunt.end)

        octopus = board(shunt.end.x - 6.5, POWER_Y - 1.6, 4.7, 3.6,
                        "Octopus", "Power distribution block")
        incoming = port(octopus, "R", 1.6, "+")
        outputs = [port(octopus, "L", offset, "+") for offset in (1.6, 0.5)]
        wire([shunt.end, incoming])
        # Common positive conductor inside the distribution assembly.
        bus_x = octopus.x + octopus.width / 2
        wire([(octopus.right, incoming[1]), (bus_x, incoming[1]), (bus_x, outputs[1][1])])
        for output, destination in zip(outputs, motor_power):
            wire([(octopus.x, output[1]), (bus_x, output[1])])
            dot((bus_x, output[1]))
            route_x = (octopus.x + destination[0]) / 2
            wire([output, (route_x, output[1]), (route_x, destination[1]), destination])

        # Pack − and the Octopus − bus are the common ground.
        wire([battery_a_neg, (battery_a_neg[0] + 0.6, POWER_Y)])
        ground((battery_a_neg[0] + 0.6, POWER_Y))
        ground(port(octopus, "B", octopus.width - 0.9, "−"))
        wire([(bus_x, outputs[1][1]), (bus_x, octopus.y)])
        converter_feed = port(octopus, "B", bus_x - octopus.x)
        wire([converter_feed, (converter_feed[0], converter_feed[1] - 0.45)])
        text((converter_feed[0], converter_feed[1] - 0.8), "to PS1 · PS2", 9)

        text((battery_b_pos[0], POWER_Y - 1.35), "Pack + · 24 V nominal", align="right")
        text((battery_a_pos[0], POWER_Y - 1.35), "Midpoint")
        text((battery_a_neg[0], POWER_Y - 1.35), "Pack −")

        notes = [
            "⏚ is one common ground, the Octopus − bus: Pack −, the FL / FR board returns, "
            "and Mega GND (one tie wire) all land there. Motor current returns only through "
            "the Octopus.",
            "PS1 and PS2 are pack-fed DC-DC converters on the Octopus (parts TBD). USB also "
            "ties the J401 ground to Mega GND, so K1 switches only the +12 V lead.",
            "D38 (ORIN_PWR_PIN) HIGH energizes K1 (jumper H) and closes NO; with J401 "
            "auto-power-on enabled, that boots the Orin. D40 is STATUS_LED_PIN.",
            "K1's coil runs from the Mega 5 V rail. If 5 V sags below 4.75 V under the coil, "
            "feed K1 from a separate regulated 5 V supply.",
            "CAUTION: Ensure +3V3 is never accidentally connected to Mega 5V. Never connect the "
            "12–19 V Orin supply to the Mega, or the 24–29.6 V robot pack to the J401.",
        ]
        for index, note in enumerate(notes):
            text((-13.0, -11.0 - 0.65 * index), note, align="left",
                 color=INK if note.startswith("CAUTION") else MUTED)


DIAGRAM = Diagram(
    name=Path(__file__).stem,
    title="Krabby — Leader system interconnections",
    hint="Leader Mega and shield, Qwiic sensor chain, battery power distribution, and "
         "Orin power control from pack-fed converters. "
         "Two 12 V batteries in series; direct VBUS taps; pack-positive feed through "
         "the 150 A fuse and shunt to the Octopus and FL / FR MCU boards. "
         "Pack VIN+ senses the fuse side; VIN− senses the outgoing side. "
         "D38 drives a relay in the Orin's +12 V lead; D40 drives the status LED; "
         "USB carries BATT and PWR messages.",
    build=build,
)
