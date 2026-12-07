# BORAT hardware guide — prototype, not physically validated

Use two TL072 DIP-8 ICs (U1 and U2) across the centre gap of a breadboard. With notch up, pins 1–4 run down the left side and 5–8 up the right side. Pin 8 is +9 V and pin 4 is −9 V, not GND. Dual supply midpoint = 0 V. Supply must be isolated/current limited. Have a lab supervisor inspect the wiring; use an oscilloscope. Use a physical switch in series with CE. Do not power the op amps from PV1. Do not use a single TL072 for this 3-amplifier circuit. 

## Wiring

| Node | Connection |
|---|---|
| Supply midpoint | ExpEYES GND, U2 pin 3 and U2 pin 5, ground rails |
| +9 V | U1 pin 8, U2 pin 8 |
| −9 V | U1 pin 4, U2 pin 4 |
| PV1 | U1 pin 3 (control non-inverting input) |
| Control feedback | U1 pin 2 → U1 pin 7 |
| CE | U1 pin 1 → 1 kΩ series resistor → physical disconnect switch → counter electrode |
| RE | Calomel electrode → U1 pin 5 |
| Reference buffer | U1 pin 6 → U1 pin 7; U1 pin 7 → A1 and U1 pin 2 |
| WE | Graphite working electrode → U2 pin 2 (virtual ground, NOT physical ground) |
| TIA feedback | U2 pin 1 ↔ Rf (1 kΩ initially) ↔ U2 pin 2; 100 pF capacitor in parallel, trial value only |
| TIA output | U2 pin 1 → A2 |
| Unused op amp | U2 pin 5 → GND; U2 pin 6 ↔ U2 pin 7 |
| CE monitor | U1 pin 1 → 100 kΩ → A3 node → 33 kΩ → GND. Check actual ratio with DMM, nominal 4.03. Do NOT connect U1 pin 1 directly to A3. |
| NTC | SEN → thermistor → GND |
| Power bypass | 100 nF from each rail to midpoint near each chip; two 10 µF capacitors across each rail to midpoint (correct electrolytic polarity: negative rail capacitor positive lead to midpoint) |

A1 = buffered RE potential, A2 = TIA voltage. E ≈ −A1, PV1 = −E, anodic-positive I = (A2 − offset)/Rf. Verify polarity on dummy. A3 max ±3.3 V; attenuate and verify actual range. The voltage divider can be affected by ADC loading. Do not connect grounded oscilloscope probe clips to virtual ground, RE or negative rail; use the circuit midpoint, and ensure supply/PC ground compatibility. The control and TIA feedback loops can oscillate on a real capacitive cell. A 100 pF capacitor is a provisional value; compensation must be evaluated by a qualified lab supervisor. If unstable, stop, redesign compensation and repeat validation. Software limit checks cannot prevent fast transients or provide a hardware failsafe.

## Dummy cell

```
U1 pin1 --- 1k driver resistor --- SWITCH --- CE dummy
                                              |
                                             1k
                                              |
U1 pin5 ------------------------------------ RE dummy
                                              |
                                             10k
                                              |
U2 pin2 ------------------------------------ WE dummy
```

At E = +0.2 V: PV1 = −0.2 V, A1 ≈ −0.2 V, A2 ≈ +0.020 V for 1 kΩ Rf (plus offset), CE drive ≈ −0.24 V. At E = −0.2 V signs reverse. Use scope checks and representative RC loads before connecting the actual cell. Do not treat the dummy calibration as full metrological verification.

## Cell

Use high-purity graphite rod as WE; fixed exposed area, clean and reproducible surface. Larger graphite CE; calomel RE tip near WE without contact. Electrically insulated 10 kΩ NTC immersed. No glass pH electrode. Borosilicate beaker and four-port insulating holder with vent. Use fresh ascorbic acid + 0.1 M KCl in distilled water; start with 5 mM trial then 50 mM if response and circuit limits permit. Calomel contains mercury compounds: handle and dispose under lab supervision. Keep electrical clips above solution. Stop on gas evolution, saturation, unexpected current or unstable feedback. Do not heat beyond electrode/probe limits. Keep solution stationary during CV.
