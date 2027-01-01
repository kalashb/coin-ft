# Coin A recordings

Recordings of **coin A**, the CoinFT now wired to the TacFT405 Rev A0 board. They were made in December 2026
through a KitProg (USB-UART, 1 Mbaud, packets `0x02 + 24 bytes + 0x03`), before the coin was moved to your
board.

**Channel order:** the same 12 channels, in the same order, that your firmware forwards. `coin.h` copies the
24 payload bytes unchanged and the host reads them as `<12H`, which is also how these were read. So
channel *k* here is `CoinSample.channels[k]`. In this document channels are numbered 1–12, and in the JSON
files they are list positions 0–11.

## What's here

| File | What it is |
|---|---|
| `grid/coinA_tweezers.json` | 13 points × 3 presses with tweezers at known positions, unknown force. Shows which channels respond where. |
| `grid/coinA_twist.json` | 5 counter-clockwise and 5 clockwise twists about the centre, by hand. |
| `grid/CoinFT_grid_points.json` | The grid the press positions come from (mm). |
| `sanity/coinA_sanity.json` | Labelled hand loads (press, pull, twist ×2, shear ×4; 3 repeats each) plus two 5-minute recordings: empty coin, and 100 g held on the centre. |
| `model/coinA_full_linear.json` | A linear fit of coin A from the sanity and grid data, with its held-out test results. |
| `model/coinA_full_tacft.json` | The same fit in your `CoinCalibration` JSON format (`matrix` / `bias` / `baseline`), for `--coin-cal`. |

Units are raw ADC **counts**. On this coin, 100 g at the centre is about **25 counts per channel**.

## Coordinate frame

Origin at the centre of the disc. **+x** points toward the "x" printed on the sensor, **+y** toward the "y",
and **+z** points out of the pressing face (right-handed). x and y follow the drawn grid, not the electrode
axes, which weren't measured.

The grid presses give each channel's position. Channels respond in groups of three:

| Channels | Quadrant |
|---|---|
| 1, 2, 9 | +x −y |
| 5, 6, 11 | +x +y |
| 3, 4, 10 | −x +y |
| 7, 8, 12 | −x −y |

This could replace the PROVISIONAL layout in the Surface tab. It's worth checking on the board first: press
near each edge and see where it lands.

## How each load was measured

Every press, twist or hand load follows the same cycle: **empty (2 s) → load held (3 s) → empty (2 s)**.

- `change`: the mean of the 12 channels during the hold, minus the average of the two empty readings either
  side (counts). Subtracting both empties cancels slow drift. This is the load's signature.
- `noise` (sanity) / `load_noise` (grid): the per-channel standard deviation during the hold (counts).
- `drift`: the mean absolute difference between the empty reading after and the one before (counts). Large
  values mean the zero moved during the load.
- `tries`: how many attempts it took. `flagged` (sanity only): `null` if the load was fine, otherwise the
  reasons it was kept anyway. **Leave flagged loads out.**

No drift tracking was running while recording. Readings are raw counts minus one fixed zero, taken when each
session started.

### Grid sessions
Each entry in `presses` has an `id` (a grid point, e.g. `i+2_j+0`; or `twist_ccw` / `twist_cw`), a `repeat`,
its position `x_mm`, `y_mm`, and the fields above. Tweezer force is unknown (`grams` is `null`). To compare
presses, normalise each `change` by its own size (for example, each channel's share of `sum(|change|)`).

### Sanity session
Each entry in `loads` has a `key` and a `level`:

| key | What was done | level |
|---|---|---|
| `press` | 100 g weight on the centre | `100.0` |
| `pull` | top PCB lifted straight up by hand | `light` |
| `twist_ccw`, `twist_cw` | twist about the centre, looking down at the pressing face | `firm` |
| `shear_px`, `shear_nx`, `shear_py`, `shear_ny` | top PCB slid toward +x, −x, +y, −y by hand | `light` |

Hand-load forces are unknown; only the press used a known weight. Flagged loads: `twist_cw` repeat 1 (it
turned into a hard press), `shear_px` repeat 3 and `shear_py` repeat 2 (drift).

What the sanity run showed: press and pull are clean opposites (−87% pattern correlation). Twists repeat well
(82–84%). Shear along ±x separates (−72%), but the −x and +y hand shears were mostly pressing.

`long.empty` and `long.constant` are time traces: `trace` is a list of 12-channel rows, each a 0.1 s average
(about 2,970 rows, 5 minutes), with `bin_s`, the per-channel `noise`, and, for `constant`, `empty_before` /
`empty_after`.

- **Empty coin:** drifts about **0.02 counts/s** (about 4 counts over 5 minutes). The coin had been on for a
  while.
- **100 g held:** the reading slid about **87 counts per channel over 5 minutes**. It was recorded after a run
  of hard hand loads, so this is most likely the coin recovering from those (creep) rather than a real change
  in load. Hand warmth wasn't ruled out. It's the kind of slow slide your drift tracking (20 s time constant)
  has to work against.

## The model

`coinA_full_linear.json` holds `W`, a 6×12 matrix. Its rows are **Fx, Fy, Fz, Mx, My, Mz** (the same order
as your `CoinCalibration.matrix`), applied to the zeroed channels (`raw − zero`).

| Axis | Unit |
|---|---|
| Fz | newtons, from known weights. A press is **negative** Fz. |
| Mx, My | N·m |
| Fx, Fy | relative units: 1.0 = a firm hand shear |
| Mz | relative units: 1.0 = a firm hand twist |

Because Fx, Fy and Mz are relative, they show direction but not newtons. `test_held_out` holds the
leave-one-out results: every load type reads in the right direction, and the 100 g press reads −0.98 N
(true −0.98 N).

To use it in your viewer:

```sh
tacft-viewer --source serial --serial-port /dev/ttyACM0 --coin-cal path/to/coinA_full_tacft.json
```

Then press **Tare** with hands off. A linear calibration has no settle, auto-zero or drift tracking in the
current host code, so re-tare when it drifts. CFT24 remains the default when `--coin-cal` is not given.

## Reading the files (Python)

```python
import json
import numpy as np

s = json.load(open("sanity/coinA_sanity.json"))
loads = [r for r in s["loads"] if not r.get("flagged")]
press = np.array([r["change"] for r in loads if r["key"] == "press"])      # (3, 12) counts
print("100 g press, mean change per channel:", press.mean(0).round(1))

empty = np.array(s["long"]["empty"]["trace"])                                # (~2970, 12)
t = np.arange(len(empty)) * s["long"]["empty"]["bin_s"]
print("empty drift, counts/s:", np.polyfit(t, empty.mean(1), 1)[0].round(3))

g = json.load(open("grid/coinA_tweezers.json"))
for p in g["presses"][:3]:
    c = np.array(p["change"])
    print(p["id"], p["x_mm"], p["y_mm"], "share:", (c / np.abs(c).sum()).round(2))

m = json.load(open("model/coinA_full_linear.json"))
W = np.array(m["W"])                                                         # rows Fx Fy Fz Mx My Mz
print("press through the model (Fx Fy Fz Mx My Mz):", (W @ press.mean(0)).round(3))
```

## Not included

- `coinA_quick`: an earlier short run whose two twist directions were mislabelled. The full sanity run
  replaces it.
- An earlier model, `coinA_linear`, made before the sanity run. `coinA_full` replaces it.
